import math
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import requests

from core.guard import active
from core.resources import ffmpeg_options
from core.timing import remote_timings, step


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


class TemporaryFailure(WhisperError):
    """A read-only status query may safely retry this failure."""


def request(address, token, route, data=None, *, session=None, timeout=(5, 10)):
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        response = (session or requests).request(
            "GET" if data is None else "POST",
            endpoint(address) + route,
            headers=headers,
            data=data,
            timeout=timeout,
            allow_redirects=False,
        )
        if response.status_code in (502, 503, 504):
            raise TemporaryFailure(f"Whisper HTTP {response.status_code}：{response.text[:180]}")
        if response.status_code != 200:
            raise ValueError(f"Whisper HTTP {response.status_code}：{response.text[:180]}")
        result = response.json()
        if not isinstance(result, dict):
            raise WhisperError("Whisper 伺服器回應格式錯誤")
        return result
    except requests.exceptions.SSLError as exc:
        raise WhisperError(f"Whisper TLS 連線失敗：{exc}") from exc
    except (
        requests.Timeout,
        requests.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
    ) as exc:
        raise TemporaryFailure(f"Whisper 連線中斷或逾時：{exc}") from exc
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


UPLOAD_LIMIT = 256 * 1024 * 1024
RATE = 16000
PART_FRAMES = 3600 * RATE


def split_point(audio, start):
    """Prefer a quiet 400 ms window near the end of a part."""
    end = start + PART_FRAMES
    window = RATE * 2 // 5
    search = min(10 * RATE, PART_FRAMES // 4)
    audio.setpos(end - search)
    best, cut = float("inf"), end
    for _ in range(search // window):
        samples = memoryview(audio.readframes(window)).cast("h")
        energy = sum(x * x for x in samples)
        if energy <= best:
            best, cut = energy, audio.tell() - window // 2
    return cut


def wav_parts(wav):
    if wav.stat().st_size <= UPLOAD_LIMIT:
        yield wav, 0, 1.0
        return
    with wave.open(str(wav), "rb") as audio:
        total = audio.getnframes()
        start = 0
        part = wav.with_name("part.wav")
        while start < total:
            end = total if total - start <= PART_FRAMES else split_point(audio, start)
            audio.setpos(start)
            with wave.open(str(part), "wb") as out:
                out.setparams((1, 2, RATE, end - start, "NONE", ""))
                while audio.tell() < end:
                    block = audio.readframes(min(RATE * 30, end - audio.tell()))
                    if not block:
                        raise WhisperError("音訊檔案不完整，請重新轉換。")
                    out.writeframesraw(block)
            yield part, start, end / total
            part.unlink()
            start = end


class AudioUpload:
    """Stream with Content-Length. Count bytes handed to the HTTP transport."""

    def __init__(self, stream, size, progress):
        self.stream = stream
        self.size = size
        self.progress = progress

    def __len__(self):
        return self.size

    def __iter__(self):
        last = 0
        while block := self.stream.read(256 * 1024):
            yield block
            sent = self.stream.tell()
            if time.monotonic() - last >= 0.5 or sent == self.size:
                last = time.monotonic()
                self.progress(
                    0.2,
                    desc=f"上傳音訊 · 已送出 {sent / 1048576:.1f} / {self.size / 1048576:.1f} MiB",
                )


def submit_part(session, part, address, token, name, force, progress, language=None):
    params = {"model": name, "force": force, "language": language or "auto"}
    guard = active.get()
    if guard and (guard.budget.background or guard.budget.shared):
        params["release_after"] = True
        if guard.budget.shared:
            params.update(
                cap=int(guard.budget.cap),
                reserve_ram=int(guard.budget.ram),
                reserve_vram=int(guard.budget.reserve),
            )
    with step("上傳音訊"), part.open("rb") as f:
        job = request(
            address,
            token,
            "/jobs?" + urlencode(params),
            AudioUpload(f, part.stat().st_size, progress),
            session=session,
            timeout=(10, 180),
        )
    if not job.get("id"):
        raise WhisperError("Whisper 未回傳任務編號")
    with step("遠端任務（含排隊）", "快取或共用" if job.get("cached") else "完成"):
        return poll_job(
            session, address, token, job["id"], progress, cached=job.get("cached", False)
        )


def part_progress(progress, index, begin, end):
    def report(value, desc):
        fraction = begin + (end - begin) * max(0, min(1, (value - 0.2) / 0.14))
        progress(0.18 + 0.16 * fraction, desc=f"音訊第 {index} 段 · {desc}")

    return report


def remote_transcribe(path, name, address, token, progress, force=False, language=None):
    with requests.Session() as session, tempfile.TemporaryDirectory() as tmp:
        if language:
            with step("確認遠端辨識語言"):
                health = request(address, token, "/health", session=session)
            if language not in health.get("languages", []):
                raise WhisperError("此遠端服務尚未支援指定辨識語言，請更新並重啟 whisper_server。")
        wav = Path(tmp) / "audio.wav"
        progress(0.14, desc="準備遠端轉錄音訊")
        try:
            with step("遠端音訊轉換"):
                subprocess.run(
                    [
                        "ffmpeg",
                        *ffmpeg_options(),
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
        output = []
        begin = 0
        for index, (part, start, end) in enumerate(wav_parts(wav), 1):
            report = part_progress(progress, index, begin, end)
            report(0.2, desc="上傳音訊至 Whisper")
            try:
                with step(f"遠端轉錄第 {index} 段"):
                    cues = submit_part(
                        session,
                        part,
                        address,
                        token,
                        name,
                        force,
                        report,
                        **({"language": language} if language else {}),
                    )
            except ValueError as exc:
                raise WhisperError(
                    f"音訊第 {index} 段（起點 {start / RATE:.2f} 秒）：{exc}"
                ) from exc
            for cue in cues:
                output.append(
                    {
                        **cue,
                        "id": len(output) + 1,
                        "start": start / RATE + cue["start"],
                        "end": start / RATE + cue["end"],
                    }
                )
            begin = end
        return output


def poll_job(session, address, token, job_id, progress, cached=False):
    delays = (2, 4, 8, 15, 20, 30)
    failures = 0
    fraction = 0
    deadline = time.monotonic() + 14400
    while time.monotonic() < deadline:
        try:
            result = request(address, token, f"/jobs/{job_id}", session=session, timeout=(10, 30))
        except TemporaryFailure as exc:
            if failures >= len(delays):
                raise WhisperError(
                    f"無法查詢 Whisper 任務 {job_id}，伺服器可能仍在轉錄。"
                    f"請檢查 {endpoint(address)}/jobs/{job_id}。最後錯誤：{exc}"
                ) from exc
            delay = delays[failures]
            failures += 1
            progress(
                0.2 + 0.14 * fraction,
                desc=f"Whisper 連線中斷，{delay} 秒後重試進度查詢（{failures}/{len(delays)}）",
            )
            time.sleep(delay)
            continue
        failures = 0
        state = result.get("state")
        if state in ("done", "error") and not cached:
            remote_timings(result.get("timings"))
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
        desc = "等待 GPU" if state == "queued" else result.get("detail", "載入模型或辨識中")
        if fraction:
            desc = f"Whisper {fraction:.0%} · {result['seconds']}/{result['duration']} 秒 · 約剩 {result['eta']} 秒"
        progress(0.2 + 0.14 * fraction, desc=desc)
        time.sleep(1)
    raise WhisperError(f"遠端轉錄等待超過四小時，任務編號 {job_id}")
