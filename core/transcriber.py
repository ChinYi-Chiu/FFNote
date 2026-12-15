# core/transcriber.py
import subprocess
from pathlib import Path

import yt_dlp

from core.config import AUDIO_DIR


def download_youtube_audio(url: str, force=False) -> dict:
    # Let yt-dlp choose clients appropriate to this release and installed runtimes.
    opts = {
        "format": "bestaudio/best",
        "js_runtimes": {"deno": {}, "node": {}},
        "quiet": True,
        "overwrites": force,
        "noplaylist": True,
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
    audio_path: Path, model_size="large-v3-turbo", device=None, compute_type=None
):
    try:
        import torch
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ValueError("本機 Whisper 未安裝，請填寫 Whisper API 位址或安裝完整版。") from exc
    # 自動判斷是否有支援 CUDA 的 NVIDIA 顯卡
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(str(audio_path), vad_filter=True, beam_size=5)

    results = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            results.append(
                {"id": len(results) + 1, "start": seg.start, "end": seg.end, "text": text}
            )
    return results, info
