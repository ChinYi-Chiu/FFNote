import hashlib
import json
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import requests
from opencc import OpenCC

from core.chunker import build_chunks
from core.config import OUTPUT_DIR
from core.corrector import (
    correct_batch,
    get_ollama_models,
    subtitle_batches,
    validate_correction,
)
from core.ollama import chat
from core.summarizer import summarize_chunks
from core.transcriber import convert_to_wav, download_youtube_audio, run_transcription
from core.transcript import Track

OFFLINE = "Ollama 未啟動或無可用模型，將不會執行 Corrector 與 Summarizer，翻譯也會略過。"


@dataclass(frozen=True)
class Settings:
    topic: str = ""
    model: str = ""
    script: str = "繁體中文"
    correct: bool = True
    summarize: bool = True
    role: str = "通用"
    prompt: str = ""
    target: str = ""
    address: str = ""


@lru_cache(maxsize=2)
def converter(script):
    return OpenCC("t2s" if script == "簡體中文" else "s2t")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def translate(text, model, target, address=""):
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": '翻譯單一字幕，不要加入其他段落、時間或解說。僅回傳 JSON {"translation":"譯文"}。',
            },
            {
                "role": "user",
                "content": json.dumps({"language": target, "text": text}, ensure_ascii=False),
            },
        ],
    }
    res = chat(address, payload, (5, 120))
    result = json.loads(res.json()["message"]["content"])["translation"]
    if not isinstance(result, str) or not result.strip():
        raise ValueError("翻譯為空")
    return " ".join(result.splitlines()).strip()


def notes(segments, settings):
    result = summarize_chunks(
        build_chunks(segments),
        settings.topic,
        settings.model,
        prompt=settings.prompt,
        strict=True,
        address=settings.address,
    )
    sections = ["# 📝 全片摘要", result["final_summary"], "---\n# 🧩 分段詳細筆記"]
    for n in result["chunk_notes"]:
        points = "\n".join("- " + point for point in n["summary_points"])
        sections.append(
            f"#### ⏱️ [{n['start']:.1f}s - {n['end']:.1f}s] Chunk {n['chunk_id']}\n"
            f"{points}\n\n**關鍵字**: {', '.join(n['keywords'])}"
        )
    return "\n\n".join(sections)


class Pipeline:
    """One workspace per browser session. Cache each node by its actual inputs."""

    def __init__(self, root=OUTPUT_DIR):
        self.root = Path(tempfile.mkdtemp(dir=root, prefix="session-"))
        self.audio = {}
        self.whisper = {}
        self.tracks = {}
        self.summaries = {}
        self.active = {}
        self.dirty = False
        self.diff = ""
        self.summary = ""

    def track(self, name, key, segments):
        track = Track(self.root / key, name, segments)
        self.tracks[key] = track
        return track

    def transcribe(self, source, whisper, script, progress):
        source = source.strip()
        if source.startswith(("https://", "http://")):
            media = source
            if media not in self.audio:
                progress(0.1, desc="下載與轉換音訊")
                info = download_youtube_audio(source)
                self.audio[media] = convert_to_wav(info["source_file"], info["id"])
            path = self.audio[media]
        else:
            path = Path(source).expanduser().resolve()
            if not source or not path.is_file():
                raise ValueError("請輸入有效的本機檔案路徑或 YouTube 網址。")
            stat = path.stat()
            media = (str(path), stat.st_size, stat.st_mtime_ns)
        key = digest((media, whisper))
        if key not in self.whisper:
            progress(0.25, desc="Whisper 轉錄")
            segments, _ = run_transcription(path, model_size=whisper)
            if not segments:
                raise ValueError("偵測不到語音。")
            self.whisper[key] = segments
        raw_key = digest(("raw", key, script))
        if raw_key not in self.tracks:
            convert = converter(script).convert
            segments = [
                dict(s, text=convert(" ".join(s["text"].splitlines()))) for s in self.whisper[key]
            ]
            self.track("raw", raw_key, segments)
        return self.tracks[raw_key]

    def correct(self, raw, settings, progress, warn):
        key = digest(
            (
                "correct",
                raw.temp.parent.name,
                raw.read(),
                settings.address,
                settings.model,
                settings.topic,
                settings.role,
            )
        )
        if key not in self.tracks:
            segments = raw.segments()
            batches = list(subtitle_batches(segments))
            changes = {}
            for i, batch in enumerate(batches):
                progress(
                    0.35 + 0.35 * i / len(batches),
                    desc=f"校正第 {i + 1}/{len(batches)} 批（{len(batch)} 段）",
                )
                try:
                    changes.update(
                        correct_batch(
                            batch,
                            settings.model,
                            settings.topic,
                            settings.role,
                            warn,
                            settings.address,
                        )
                    )
                except requests.RequestException as exc:
                    warn(f"Ollama 校正中斷，未完成的字幕保留原文：{exc}")
                    break
            output = []
            convert = converter(settings.script).convert
            for s in segments:
                candidate = changes.get(str(s["id"]), s["text"])
                text = validate_correction(s["text"], convert(candidate))
                output.append(dict(s, text=text))
            self.track("corrected", key, output)
        return self.tracks[key]

    def run(self, source, whisper, settings, progress, warn):
        online = settings.model in get_ollama_models(settings.address)
        if not online:
            warn(OFFLINE)
        raw = self.transcribe(source, whisper, settings.script, progress)
        self.active = {"raw": raw}
        self.settings = settings
        self.diff = ""
        if online and settings.correct:
            try:
                corrected = self.correct(raw, settings, progress, warn)
                self.active["corrected"] = corrected
                self.diff = (
                    "\n".join(
                        f"[{a['id']:03}] {a['text']} → {b['text']}"
                        for a, b in zip(raw.segments(), corrected.segments())
                        if a["text"] != b["text"]
                    )
                    or "未發現明顯錯別字修正。"
                )
            except ValueError as exc:
                warn(str(exc))
                online = False
        self.downstream(progress, warn, online)

    def downstream(self, progress, warn, online=None):
        settings = self.settings
        source = self.active.get("corrected", self.active["raw"])
        self.active.pop("translated", None)
        self.summary = ""
        self.dirty = False
        if online is None:
            online = settings.model in get_ollama_models(settings.address)
            if not online:
                warn(OFFLINE)
        if not online:
            return
        segments = source.segments()
        base = (segments, settings.model, settings.address)
        if settings.summarize:
            key = digest((base, settings.topic, settings.prompt))
            try:
                if key not in self.summaries:
                    progress(0.75, desc="生成筆記")
                    self.summaries[key] = notes(segments, settings)
                self.summary = self.summaries[key]
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ) as exc:
                warn(f"筆記生成失敗：{exc}")
        if settings.target:
            key = digest(("translation", base, settings.target))
            try:
                if key not in self.tracks:
                    output = []
                    for i, s in enumerate(segments):
                        progress(
                            0.85 + 0.14 * i / len(segments), desc=f"翻譯 {i + 1}/{len(segments)}"
                        )
                        text = (
                            translate(s["text"], settings.model, settings.target, settings.address)
                            if s["text"]
                            else ""
                        )
                        output.append(dict(s, text=text))
                    self.track("translated", key, output)
                self.active["translated"] = self.tracks[key]
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                warn(f"翻譯失敗：{exc}")

    def text(self, name):
        return self.active[name].read() if name in self.active else ""
