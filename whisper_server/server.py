"""Single-process FFNote Whisper service. One inference worker owns the GPU."""

import hashlib
import logging
import os
import secrets
import subprocess
import tempfile
import time
import wave
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

from fastapi import Depends, FastAPI, HTTPException, Request

if __package__:
    from .hardware import release, server_guard, snapshot
    from .model_download import model_path
else:
    from hardware import release, server_guard, snapshot
    from model_download import model_path

MODELS = ("large-v3-turbo", "large-v3", "medium", "small")
LIMIT = 256 * 1024 * 1024
IDLE = int(os.getenv("WHISPER_IDLE_SECONDS", "120"))
TOKEN = os.getenv("WHISPER_TOKEN", "")
jobs = {}
lock = Lock()
queue = Queue(maxsize=6)
loaded = None
model = None


def authorize(request: Request):
    if TOKEN and not secrets.compare_digest(
        request.headers.get("Authorization", ""), "Bearer " + TOKEN
    ):
        raise HTTPException(401, "Whisper token 無效")


app = FastAPI(dependencies=[Depends(authorize)])


def gpu_info():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "無法取得 GPU 狀態"


@app.get("/health")
def health():
    return {
        "languages": ["auto", "en", "ja"],
        "models": MODELS,
        "gpu": gpu_info(),
        "loaded": loaded,
        "queued": queue.qsize(),
    }


@app.get("/resources")
def resources():
    return {**snapshot(), "loaded": loaded, "busy": bool(queue.unfinished_tasks)}


def unload():
    global model, loaded
    previous = model
    model = loaded = None
    try:
        release(previous)
    except RuntimeError:
        logging.getLogger(__name__).warning("Whisper release failed", exc_info=True)


@contextmanager
def timed(job, name):
    start = datetime.now().astimezone().isoformat(timespec="milliseconds")
    begin = time.monotonic()
    job.update(detail=name)
    status = "完成"
    try:
        yield
    except Exception:
        status = "失敗"
        raise
    finally:
        row = {
            "step": name,
            "start": start,
            "end": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "seconds": round(time.monotonic() - begin, 4),
            "status": status,
        }
        job["timings"] = [*job.get("timings", []), row]


def transcribe(path, name, job):
    global model, loaded
    from faster_whisper import WhisperModel

    if name != loaded:
        unload()
        with timed(job, "檢查或下載模型"):
            folder = model_path(name, lambda text: job.update(detail=text))
        with timed(job, "載入模型至 GPU"):
            server_guard(name, False, *job.get("budget", ()))
            model = WhisperModel(folder, device="cuda", compute_type="float16", num_workers=1)
        loaded = name
    server_guard(name, True, *job.get("budget", ()))
    with timed(job, "語音偵測與轉錄"):
        return infer(path, job)


def infer(path, job):
    segments, info = model.transcribe(
        str(path), vad_filter=True, beam_size=5, language=job.get("language"), task="transcribe"
    )
    out = []
    started = time.monotonic()
    for seg in segments:
        if seg.text.strip():
            out.append(
                {"id": len(out) + 1, "start": seg.start, "end": seg.end, "text": seg.text.strip()}
            )
        fraction = min(0.99, seg.end / max(info.duration, 0.001))
        elapsed = time.monotonic() - started
        job.update(
            progress=fraction,
            seconds=round(seg.end),
            duration=round(info.duration),
            eta=round(elapsed * (1 - fraction) / max(fraction, 0.001)),
        )
    return out


def expire():
    with lock:
        for key in list(jobs):
            if jobs[key].get("expires", float("inf")) < time.monotonic():
                del jobs[key]


def worker():
    last = time.monotonic()
    while True:
        try:
            path, name, job = queue.get(timeout=5)
        except Empty:
            expire()
            if time.monotonic() - last >= IDLE:
                unload()
            continue
        try:
            job.update(state="running")
            segments = transcribe(path, name, job)
            info = snapshot()
            if (
                job.get("release_after")
                or IDLE == 0
                or (info["ram"] is not None and info["ram"] < 3072)
                or any(g["free"] < 4096 for g in info["gpus"])
            ):
                unload()
            job.update(segments=segments, state="done", expires=time.monotonic() + 3600)
        except Exception as exc:
            logging.getLogger(__name__).exception("Whisper inference failed")
            unload()
            job.update(
                state="error",
                error=str(exc)
                if isinstance(exc, MemoryError) and str(exc).startswith("伺服器")
                else "轉錄失敗，請查看 Whisper 伺服器紀錄及 GPU 可用記憶體。",
                expires=time.monotonic() + 600,
            )
        finally:
            path.unlink(missing_ok=True)
            queue.task_done()
            last = time.monotonic()
            if IDLE == 0:
                unload()


Thread(target=worker, daemon=True).start()


@app.post("/jobs")
async def submit(
    request: Request,
    model: str,
    force: bool = False,
    language: str = "auto",
    release_after: bool = False,
    reserve_ram: int = 0,
    reserve_vram: int = 0,
    cap: int = 0,
):
    if language not in ("auto", "en", "ja"):
        raise HTTPException(400, "不支援的辨識語言")
    if model not in MODELS:
        raise HTTPException(400, "不支援的模型")
    checksum = hashlib.sha256()
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = Path(f.name)
            async for chunk in request.stream():
                if f.tell() + len(chunk) > LIMIT:
                    raise HTTPException(413, "音訊超過 256 MiB，請分段處理")
                checksum.update(chunk)
                f.write(chunk)
        try:
            with wave.open(str(path)) as wav:
                if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (
                    1,
                    16000,
                    2,
                ) or not wav.getnframes():
                    raise HTTPException(400, "需要 16 kHz 單聲道 PCM16 WAV")
        except (wave.Error, EOFError) as exc:
            raise HTTPException(400, "無效 WAV") from exc
        key = (model, language, checksum.hexdigest())
        expire()
        with lock:
            if not force:
                for token, job in reversed(jobs.items()):
                    if job["key"] == key and job["state"] != "error":
                        return {"id": token, "cached": True}
            if queue.full() or len(jobs) >= 256:
                raise HTTPException(503, "佇列已滿，請稍後再試")
            token = secrets.token_hex(16)
            jobs[token] = {
                "key": key,
                "release_after": release_after,
                "budget": (reserve_ram, reserve_vram, cap),
                "language": None if language == "auto" else language,
                "state": "queued",
                "progress": 0,
            }
            queue.put_nowait((path, model, jobs[token]))
            path = None
            return {"id": token, "cached": False}
    finally:
        if path:
            path.unlink(missing_ok=True)


@app.get("/jobs/{token}")
def status(token: str):
    with lock:
        if token not in jobs:
            raise HTTPException(404, "找不到任務或已過期")
        result = jobs[token].copy()
        result.pop("budget", None)
    result.pop("key")
    return result
