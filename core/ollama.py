"""Ollama native API. The endpoint is scoped to a single pipeline invocation."""

import hashlib
import time
from urllib.parse import urlsplit

import requests

from core.guard import active
from core.resilience import gate, memory, profile, warn
from core.resources import cpu_only, threads
from core.timing import metric, now

LOCAL = "http://localhost:11434"


def normalize_endpoint(address=""):
    address = (address or "").strip()
    if not address:
        return LOCAL
    if "://" not in address:
        address = "http://" + address
    try:
        url = urlsplit(address)
        port = url.port
        host = url.hostname
    except ValueError as exc:
        raise ValueError("Ollama 主機或連接埠格式錯誤。") from exc
    if (
        url.scheme not in ("http", "https")
        or not host
        or port == 0
        or url.username is not None
        or url.query
        or url.fragment
        or "\\" in address
        or any(c.isspace() for c in address)
    ):
        raise ValueError("請輸入 HTTP 或 HTTPS 伺服器位址，不含帳密、查詢參數或片段。")
    path = url.path.rstrip("/")
    for suffix in ("/api/tags", "/api/chat", "/api"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return f"{url.scheme}://{url.netloc}{path}"


class ModelListError(ValueError):
    """The server does not implement the Ollama model list contract."""


def list_models(address=""):
    url = normalize_endpoint(address)
    try:
        response = requests.get(url + "/api/tags", timeout=(3, 5), allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(
                f"模型清單請求失敗（HTTP {response.status_code}），請檢查 API 位址及存取權限。"
            )
        data = response.json()
    except requests.Timeout as exc:
        raise ValueError("連線逾時，請檢查網路與防火牆。") from exc
    except requests.exceptions.SSLError as exc:
        raise ValueError("HTTPS 憑證驗證失敗。") from exc
    except requests.exceptions.JSONDecodeError as exc:
        raise ValueError("伺服器未回傳 JSON，請確認為 Ollama 原生 API。") from exc
    except requests.RequestException as exc:
        raise ValueError("無法連線，請確認 Ollama 已啟動、位址和連接埠正確且允許連入。") from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ModelListError("伺服器回應缺少 Ollama 模型清單。")
    names = []
    for item in data["models"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("name"), str)
            or not item["name"].strip()
        ):
            raise ValueError("Ollama 模型清單格式錯誤。")
        names.append(item["name"])
    return names


def chat(address, payload, timeout, *, speculative=False):
    if urlsplit(normalize_endpoint(address)).hostname in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        options = dict(payload.get("options", {}))
        if threads.get():
            options["num_thread"] = threads.get()
        if cpu_only.get():
            options["num_gpu"] = 0
        if threads.get() or cpu_only.get():
            payload = {**payload, "options": options}
    endpoint = normalize_endpoint(address)
    local = urlsplit(endpoint).hostname in ("localhost", "127.0.0.1", "::1")
    model = payload.get("model", "")
    key = (endpoint, model, local and cpu_only.get())
    for attempt, delay in enumerate((0, 3, 8, 20, 40), 1):
        if delay:
            warn(f"Ollama 連線異常，{delay} 秒後重試（{attempt - 1}/4）")
            time.sleep(delay)
        gate()
        guard = active.get()
        if guard and model:
            try:
                plan = guard.plan(endpoint, model)
            except ValueError as exc:
                raise requests.RequestException(str(exc)) from exc
            if speculative and (not guard.group_notes or profile(key)[1]):
                raise requests.RequestException("資源狀態改變，改為逐段處理。")
            payload = {
                **payload,
                "options": {**payload.get("options", {}), **plan},
            }
            if guard.owned:
                payload["keep_alive"] = "5s"
        available = memory()
        options = dict(payload.get("options", {}))
        if model and (profile(key)[1] or (local and available is not None and available < 2048)):
            options["num_batch"] = min(options.get("num_batch", 128), 128)
        start, begin = now(), time.monotonic()
        status = None
        data = {}
        ok = False
        try:
            response = requests.post(
                endpoint + "/api/chat",
                json={**payload, "options": options},
                timeout=timeout,
                allow_redirects=False,
            )
            status = response.status_code
            if response.is_redirect is True:
                raise requests.RequestException("Ollama API 要求重新導向，請填寫最終伺服器位址。")
            response.raise_for_status()
            if isinstance(response, requests.Response):
                data = response.json()
                if not isinstance(data, dict):
                    data = {}
            if guard and not guard.sampled:
                # Sample again on the request after initial load, even on a fast GPU.
                guard.sampled = True
                guard.checked = float("-inf")
            ok = True
            return response
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.HTTPError,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            if isinstance(exc, requests.exceptions.SSLError) or (
                isinstance(exc, requests.HTTPError) and status not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            profile(key, failed=True)
            if speculative or attempt == 5:
                raise
        finally:

            def number(name, data=data):
                value = data.get(name)
                return value if isinstance(value, (int, float)) and value > 0 else 0

            count, duration = number("eval_count"), number("eval_duration")
            speed = round(count * 1e9 / duration, 2) if duration else 0
            slow = profile(key, speed if count >= 64 else None)[0]
            metric(
                start=start,
                end=now(),
                seconds=round(time.monotonic() - begin, 4),
                model=model,
                endpoint="local" if local else hashlib.sha256(endpoint.encode()).hexdigest()[:12],
                status="完成" if ok else "失敗",
                attempt=attempt,
                http=status if isinstance(status, int) else None,
                input_tokens=number("prompt_eval_count"),
                output_tokens=count,
                load_ms=number("load_duration") / 1e6,
                prompt_ms=number("prompt_eval_duration") / 1e6,
                eval_ms=duration / 1e6,
                tokens_s=speed,
                slow=slow,
                available_mib=available,
                num_ctx=options.get("num_ctx", "auto"),
                num_batch=options.get("num_batch", "auto"),
            )
            if slow:
                warn(f"{model} 降至 {speed} tokens/s，低於近期中位數四成，暫時降低推論批量")
