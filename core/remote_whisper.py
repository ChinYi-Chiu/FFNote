import math
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


def endpoint(address):
    address = address.strip().rstrip("/")
    if "://" not in address:
        address = "http://" + address
    url = urlsplit(address)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
    ):
        raise ValueError("請填寫 Whisper 伺服器的 HTTP 或 HTTPS 位址。")
    return address


class WhisperError(ValueError):
    """Invalid Whisper service response."""


def request(address, token, route, data=None):
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        response = requests.request(
            "GET" if data is None else "POST",
            endpoint(address) + route,
            headers=headers,
            data=data,
            timeout=(5, 180 if data else 10),
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise ValueError(f"Whisper HTTP {response.status_code}：{response.text[:180]}")
        result = response.json()
        if not isinstance(result, dict):
            raise WhisperError("Whisper 伺服器回應格式錯誤")
        return result
    except requests.RequestException as exc:
        raise ValueError(f"無法取得 Whisper 回應：{exc}") from exc


def check_server(address, token):
    if not address.strip():
        return "本機轉錄（不傳送音訊）"
    try:
        info = request(address, token, "/health")
        return (
            f"已連線 · GPU、可用及總顯存：{info['gpu']} · 已載入：{info['loaded'] or '無'}"
            f" · 排隊：{info['queued']} · 支援：{', '.join(info['models'])}"
        )
    except (ValueError, KeyError, TypeError) as exc:
        return f"Whisper 檢查失敗：{exc}"


def remote_transcribe(path, name, address, token, progress, force=False):
    from urllib.parse import urlencode

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        progress(0.14, desc="準備遠端轉錄音訊")
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(wav),
                ],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError("FFmpeg 無法轉換音訊，請檢查輸入檔。") from exc
        progress(0.18, desc="上傳音訊至 Whisper")
        with wav.open("rb") as f:
            job = request(address, token, "/jobs?" + urlencode({"model": name, "force": force}), f)
    if not job.get("id"):
        raise ValueError("Whisper 未回傳任務編號")
    deadline = time.monotonic() + 14400
    while time.monotonic() < deadline:
        result = request(address, token, "/jobs/" + str(job["id"]))
        state = result.get("state")
        if state == "done":
            segments = result.get("segments")
            if not isinstance(segments, list):
                raise ValueError("Whisper 回傳的逐字稿格式錯誤")
            for i, s in enumerate(segments, 1):
                if (
                    not isinstance(s, dict)
                    or not isinstance(s.get("text"), str)
                    or not all(
                        isinstance(s.get(k), (int, float)) and math.isfinite(s[k])
                        for k in ("start", "end")
                    )
                    or not 0 <= s["start"] <= s["end"]
                ):
                    raise ValueError("Whisper 字幕時間或文字無效")
                s["id"] = i
            return segments
        if state not in ("running", "queued"):
            raise ValueError(result.get("error", "無效的 Whisper 任務狀態"))
        fraction = result.get("progress", 0)
        desc = "等待 GPU" if state == "queued" else "載入模型或辨識中"
        if fraction:
            desc = f"Whisper {fraction:.0%} · {result['seconds']}/{result['duration']} 秒 · 約剩 {result['eta']} 秒"
        progress(0.2 + 0.14 * fraction, desc=desc)
        time.sleep(1)
    raise ValueError("遠端轉錄等待超過四小時")
