# core/transcriber.py
import subprocess
from pathlib import Path

import yt_dlp

from core.config import AUDIO_DIR
from core.guard import active
from core.resources import cpu_only, ffmpeg_options, threads
from core.timing import download_reporter, report, step
from whisper_server.hardware import release


def download_youtube_audio(url: str, force=False) -> dict:
    def progress_hook(event):
        if event.get("status") == "downloading":
            size = event.get("total_bytes") or event.get("total_bytes_estimate")
            received = event.get("downloaded_bytes", 0)
            label = f"下載音訊 · {received / 1048576:.1f} MiB"
            if size:
                label += f" / {size / 1048576:.1f} MiB"
            report(0.08 * min(1, received / size) if size else 0, label)

    # Let yt-dlp choose clients appropriate to this release and installed runtimes.
    opts = {
        "format": "bestaudio/best",
        "js_runtimes": {"deno": {}, "node": {}},
        "quiet": True,
        "overwrites": force,
        "noplaylist": True,
        "progress_hooks": [progress_hook],
        "outtmpl": str(AUDIO_DIR / "%(id)s.source.%(ext)s"),
    }
    legacy = {"youtube": {"player_client": ["android", "ios", "mweb", "web"]}}
    for clients in (None, legacy):
        if clients:
            opts = {**opts, "extractor_args": clients}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    raise ValueError("未取得影片資訊，請檢查網址。")
                downloads = info.get("requested_downloads") or [info]
                source = Path(downloads[0].get("filepath") or ydl.prepare_filename(info))
                break
        except yt_dlp.utils.DownloadError as exc:
            message = str(exc)
            if any(
                reason in message.lower()
                for reason in (
                    "requested format is not available",
                    "no video formats found",
                    "only images are available",
                    "no formats found",
                )
            ):
                if clients is None:
                    continue
                raise ValueError(
                    "YouTube 未提供可用的音訊格式。請更新 yt-dlp[default]，"
                    "安裝 Deno 並重新啟動 FFNote。若影片受限，可改用本機音訊。"
                ) from exc
            raise ValueError(f"YouTube 下載失敗：{message}") from exc

    if not source.is_file() or not source.stat().st_size:
        raise ValueError("找不到下載完成的音訊檔，請重新下載。")
    return {
        "id": info["id"],
        "title": info.get("title", "youtube_video"),
        "duration": info.get("duration"),
        "uploader": info.get("uploader"),
        "source_file": source,
    }


def convert_to_wav(source_file: Path, video_id: str) -> Path:
    output_wav = AUDIO_DIR / f"{video_id}.wav"
    cmd = [
        "ffmpeg",
        *ffmpeg_options(),
        "-y",
        "-i",
        str(source_file),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(output_wav),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return output_wav


def run_transcription(
    audio_path: Path, model_size="large-v3-turbo", device=None, compute_type=None, language=None
):
    try:
        import torch
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ValueError("本機 Whisper 未安裝，請填寫 Whisper API 位址或安裝完整版。") from exc
    # 自動判斷是否有支援 CUDA 的 NVIDIA 顯卡
    if cpu_only.get():
        device = "cpu"
    elif device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from whisper_server.model_download import model_path

    with step("檢查或下載本機 Whisper 模型"):
        folder = model_path(model_size, download_reporter(0.14))
    guard = active.get()
    if guard:
        if device == "cuda" and compute_type is None:
            import ctranslate2

            try:
                if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
                    device = "cpu"
            except (RuntimeError, ValueError):
                device = "cpu"
        device = guard.whisper_device(model_size, device == "cuda")
    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    with step("載入本機 Whisper 模型"):
        model = WhisperModel(
            folder,
            device=device,
            compute_type=compute_type,
            **({"cpu_threads": threads.get()} if threads.get() else {}),
        )
    try:
        if guard:
            guard.check_whisper(device)
        with step("本機語音偵測與轉錄"):
            return infer(model, audio_path, language)
    finally:
        release(model)


def infer(model, audio_path, language):
    report(0.18, "語音偵測與轉錄")
    segments, info = model.transcribe(
        str(audio_path), vad_filter=True, beam_size=5, language=language, task="transcribe"
    )

    results = []
    for seg in segments:
        if info.duration:
            fraction = min(1, seg.end / info.duration)
            report(
                0.18 + 0.16 * fraction,
                f"本機轉錄 {fraction:.0%} · {seg.end:.0f}/{info.duration:.0f} 秒",
            )
        text = seg.text.strip()
        if text:
            results.append(
                {"id": len(results) + 1, "start": seg.start, "end": seg.end, "text": text}
            )
    return results, info
