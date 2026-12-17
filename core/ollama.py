"""Ollama native API. The endpoint is scoped to a single pipeline invocation."""

from urllib.parse import urlsplit

import requests

from core.resources import cpu_only, threads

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


def chat(address, payload, timeout):
    if urlsplit(normalize_endpoint(address)).hostname in ("localhost", "127.0.0.1", "::1"):
        options = dict(payload.get("options", {}))
        if threads.get():
            options["num_thread"] = threads.get()
        if cpu_only.get():
            options["num_gpu"] = 0
        if threads.get() or cpu_only.get():
            payload = {**payload, "options": options}
    response = requests.post(
        normalize_endpoint(address) + "/api/chat",
        json=payload,
        timeout=timeout,
        allow_redirects=False,
    )
    if response.is_redirect is True:
        raise requests.RequestException("Ollama API 要求重新導向，請填寫最終伺服器位址。")
    response.raise_for_status()
    return response
