import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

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
from core.guard import Budget, context_size, manage
from core.notes_export import select_notes
from core.ollama import chat
from core.remote_whisper import remote_transcribe
from core.resources import limits
from core.runs import record
from core.speakers import classify, split_label
from core.summarizer import IncompleteSummary, integrate_notes, summarize_chunks
from core.timing import cached, execution, step
from core.transcriber import convert_to_wav, download_youtube_audio, run_transcription
from core.transcript import Track

SCRIPTS = {"繁體中文": None, "簡體中文": None, "英文": "en", "日文": "ja"}

STAGES = {
    "auto": "自動（沿用快取）",
    "full": "從下載開始（全部重跑）",
    "whisper": "從 Whisper 開始（沿用音訊）",
    "correct_only": "只重新校正原稿",
    "correct": "從原稿重新校正（跳過下載及 Whisper）",
    "downstream": "重做筆記與翻譯（沿用校正稿或原稿）",
    "summary": "重做整個筆記",
    "integrate": "只重做整合筆記",
    "translation": "只重做翻譯",
}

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
    whisper_address: str = ""
    speakers: tuple[str, ...] = ()
    threads: int = 0
    cpu_only: bool = False
    budget: Budget | None = None


@lru_cache(maxsize=2)
def converter(script):
    return OpenCC("t2s" if script == "簡體中文" else "s2t")


def convert_text(text, script):
    return text if SCRIPTS[script] else converter(script).convert(text)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def translate(text, model, target, address=""):
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "think": False,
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
    data = res.json()
    if data.get("done_reason") == "length":
        raise ValueError("翻譯回應遭截斷")
    result = json.loads(data["message"]["content"])["translation"]
    if not isinstance(result, str) or not result.strip():
        raise ValueError("翻譯為空")
    return " ".join(result.splitlines()).strip()


def translate_batch(words, settings):
    schema = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in words},
        "required": list(words),
        "additionalProperties": False,
    }
    payload = {
        "model": settings.model,
        "stream": False,
        "think": False,
        "format": schema,
        "options": {"temperature": 0.1, "num_ctx": 4096},
        "messages": [
            {
                "role": "system",
                "content": "將每個字幕值分別翻譯為指定語言。保持原編號，逐行一對一，禁止合併、移動內容或補充說明。只輸出編號對譯文的 JSON 物件。",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"language": settings.target, "cues": words}, ensure_ascii=False
                ),
            },
        ],
    }
    try:
        data = chat(settings.address, payload, (5, 180)).json()
        result = json.loads(data["message"]["content"])
        if (
            not isinstance(result, dict)
            or len(result) * 2 < len(words)
            or not result.keys() <= words.keys()
            or data.get("done_reason") == "length"
        ):
            return {}
        return {
            k: v.strip()
            for k, v in result.items()
            if isinstance(v, str) and v.strip() and len(v.splitlines()) == 1
        }
    except requests.HTTPError as exc:
        if exc.response is None or exc.response.status_code not in (400, 422):
            raise
        return {}
    except (ValueError, KeyError, TypeError):
        return {}


def translate_segments(segments, settings, progress):
    output = []
    start = 0
    while start < len(segments):
        end = start
        size = 0
        while end < len(segments) and end - start < 12:
            size += len(segments[end]["text"].encode())
            if end > start and size > 1200:
                break
            end += 1
        progress(
            0.85 + 0.14 * start / len(segments),
            desc=f"翻譯 {start + 1}–{end}/{len(segments)}",
        )
        batch = segments[start:end]
        pairs = [split_label(s) for s in batch]
        words = {str(s["id"]): text for s, (_, text) in zip(batch, pairs, strict=True) if text}
        with step(f"翻譯 {start + 1}–{end}/{len(segments)}"):
            results = translate_batch(words, settings) if len(words) >= 4 else {}
            for s, (label, text) in zip(batch, pairs, strict=True):
                value = results.get(str(s["id"]))
                if not value and text:
                    value = translate(text, settings.model, settings.target, settings.address)
                output.append(dict(s, text=label + (value or "")))
        start = end
    return output


def notes(segments, settings):
    result = summarize_chunks(
        build_chunks(
            segments,
            max_chars=550 if context_size(settings.address, settings.model) == 4096 else 1200,
        ),
        settings.topic,
        settings.model,
        prompt=settings.prompt
        + (
            " 保留【講者】與其發言的對應，不推測未標明的發言人。"
            if any(s.get("speaker_label") for s in segments)
            else ""
        ),
        strict=True,
        address=settings.address,
    )
    return render_notes(result)


def render_notes(result):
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
        self.timing = None
        self.source = ""
        self.whisper_name = "large-v3-turbo"
        self.root = Path(tempfile.mkdtemp(dir=root, prefix="session-"))
        self.prefetched = None
        self.on_audio_ready = None
        self.audio = {}
        self.titles = {}
        self.media_title = ""
        self.voice_cache = {}
        self.whisper = {}
        self.tracks = {}
        self.summaries = {}
        self.active = {}
        self.dirty = False
        self.diff = ""
        self.summary = ""

    def track(self, name, key, segments):
        track = Track(self.root / uuid4().hex, name, segments)
        self.tracks[key] = track
        return track

    def transcribe(self, source, whisper, script, progress, address="", token="", stage="auto"):
        source = source.strip()
        if source.startswith(("https://", "http://")):
            media = source
            if (
                stage == "full"
                or media not in self.audio
                or (stage == "whisper" and not Path(self.audio[media]).is_file())
            ):
                progress(0, desc="下載音訊")
                with step("下載音訊"):
                    info = (
                        download_youtube_audio(source, force=True)
                        if stage == "full"
                        else self.prefetched or download_youtube_audio(source)
                    )
                self.prefetched = None
                self.titles[media] = info.get("title", "")
                with step("轉換音訊"):
                    self.audio[media] = convert_to_wav(info["source_file"], info["id"])
            else:
                cached("下載與轉換音訊")
            path = self.audio[media]
            self.media_title = self.titles.get(media, "")
        else:
            path = Path(source).expanduser().resolve()
            if not source or not path.is_file():
                raise ValueError("請輸入有效的本機檔案路徑或 YouTube 網址。")
            self.media_title = path.stem
            stat = path.stat()
            media = (str(path), stat.st_size, stat.st_mtime_ns)
        if self.on_audio_ready:
            self.on_audio_ready()
        language = SCRIPTS[script]
        key = digest((media, whisper, address, language))
        force = stage in ("full", "whisper")
        if force or key not in self.whisper:
            progress(0.12, desc="Whisper 轉錄")
            with step("Whisper 轉錄"):
                if address:
                    segments = remote_transcribe(
                        path,
                        whisper,
                        address,
                        token,
                        progress,
                        force,
                        **({"language": language} if language else {}),
                    )
                else:
                    segments, _ = run_transcription(path, model_size=whisper, language=language)
                if not segments:
                    raise ValueError("偵測不到語音。")
            self.whisper[key] = (uuid4().hex, segments)
        else:
            cached("Whisper 轉錄")
        raw_key = digest(("raw", self.whisper[key][0], script))
        if raw_key not in self.tracks:
            with step("產生原稿"):
                segments = [
                    dict(s, text=convert_text(" ".join(s["text"].splitlines()), script))
                    for s in self.whisper[key][1]
                ]
                self.track("raw", raw_key, segments)
        else:
            cached("產生原稿")
        return self.tracks[raw_key]

    def label_speakers(self, raw, source, labels, progress):
        key = (raw.temp.parent.name, len(labels))
        if key not in self.voice_cache:
            with step("辨識講者（實驗）"):
                self.voice_cache[key] = classify(
                    self.audio.get(source.strip(), Path(source.strip()).expanduser()),
                    raw.segments(),
                    labels,
                    progress,
                )
        assigned = self.voice_cache[key]
        track_key = digest(("speakers", key, raw.read(), labels))
        if track_key not in self.tracks:
            mapping = dict(zip(dict.fromkeys(v for v in assigned if v != "待確認"), labels))
            cues = [
                dict(
                    s,
                    speaker_label=True,
                    text=f"【{mapping.get(v, '待確認')}】{s['text']}",
                )
                for s, v in zip(raw.segments(), assigned, strict=True)
            ]
            self.track("raw", track_key, cues)
        return self.tracks[track_key]

    def correct(self, raw, settings, progress, warn, force=False):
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
        if force or key not in self.tracks:
            segments = raw.segments()
            labels = {}
            for s in segments:
                labels[s["id"]], s["text"] = split_label(s)
            batches = list(subtitle_batches(segments))
            changes = {}
            for i, batch in enumerate(batches):
                progress(
                    0.35 + 0.35 * i / len(batches),
                    desc=f"校正第 {i + 1}/{len(batches)} 批（{len(batch)} 段）",
                )
                try:
                    with step(f"校正 {i + 1}/{len(batches)}"):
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
            for s in segments:
                candidate = changes.get(str(s["id"]), s["text"])
                text = validate_correction(s["text"], convert_text(candidate, settings.script))
                output.append(dict(s, text=labels[s["id"]] + text))
            self.track("corrected", key, output)
        else:
            cached("校正結果")
        return self.tracks[key]

    def run(self, source, whisper, settings, progress, warn, stage="auto", token=""):
        with (
            limits(settings.threads, settings.cpu_only, settings.budget),
            manage(settings.budget, settings.whisper_address, token),
            execution(self, progress) as report,
        ):
            from core.timing import set_warning

            set_warning(warn, whisper, settings.whisper_address)
            self._run(source, whisper, settings, report, warn, stage, token)

    def _run(self, source, whisper, settings, progress, warn, stage, token):
        if stage not in STAGES:
            raise ValueError("未知執行起點")
        reuse = stage in (
            "correct",
            "correct_only",
            "downstream",
            "summary",
            "integrate",
            "translation",
        )
        if stage == "correct_only" and SCRIPTS[settings.script]:
            raise ValueError("同音校正只支援中文。英文與日文請選擇重做筆記或翻譯。")
        if reuse and "raw" not in self.active:
            raise ValueError("請先載入 Run 或產生原稿。")
        with step("檢查 Ollama"):
            online = settings.model in get_ollama_models(settings.address)
        if reuse and not online:
            raise ValueError("無可用的 Ollama 模型，已保留原稿。請先檢查模型。")
        if not online:
            warn(OFFLINE)
        if reuse:
            raw = self.active["raw"]
            cached("沿用現有逐字稿")
            if stage not in ("correct", "correct_only"):
                self.settings = settings
                self._downstream(progress, warn, online, stage)
                return
        else:
            raw = self.transcribe(
                source,
                whisper,
                settings.script,
                progress,
                settings.whisper_address,
                token,
                stage,
            )
            if settings.speakers:
                try:
                    raw = self.label_speakers(raw, source, settings.speakers, progress)
                except (
                    ImportError,
                    ValueError,
                    OSError,
                    subprocess.SubprocessError,
                ) as exc:
                    warn(f"講者辨識失敗，保留無標記原稿 · {exc}")
            self.source = source
            self.whisper_name = whisper
        self.active = {"raw": raw}
        self.settings = settings
        self.diff = ""
        if online and (settings.correct or reuse) and SCRIPTS[settings.script]:
            warn("英文與日文原稿略過中文同音校正。")
        elif online and (settings.correct or reuse):
            try:
                with step("逐字稿校正"):
                    corrected = self.correct(raw, settings, progress, warn, reuse)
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
        if stage == "correct_only":
            self.summary = ""
            self.dirty = False
            record(self)
            return
        self._downstream(progress, warn, online, stage)

    def downstream(self, progress, warn, online=None, stage="auto", token=""):
        with (
            limits(self.settings.threads, self.settings.cpu_only, self.settings.budget),
            manage(self.settings.budget, self.settings.whisper_address, token),
            execution(self, progress) as report,
        ):
            self._downstream(report, warn, online, stage)

    def _downstream(self, progress, warn, online, stage):
        settings = self.settings
        source = self.active.get("corrected", self.active["raw"])
        if stage == "integrate":
            try:
                details = select_notes(self.summary, "只輸出分段筆記")
            except ValueError as exc:
                raise ValueError("請先載入有分段筆記的 Run，或選「重做整個筆記」。") from exc
            body = details.partition("\n")[2].strip()
            if not body:
                raise ValueError("分段筆記是空的，請先選「重做整個筆記」。")
            parts = re.split(r"(?m)(?=^#### ⏱️ )", body)
            progress(0.8, desc="沿用分段筆記，重新整合")
            try:
                with step("重新整合筆記"):
                    result = integrate_notes(
                        [p.strip() for p in parts if p.strip()],
                        settings.topic,
                        settings.model,
                        settings.prompt,
                        settings.address,
                    )
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ) as exc:
                raise ValueError(f"整合失敗，已保留原筆記：{exc}") from exc
            self.summary = f"# 📝 全片摘要\n\n{result}\n\n---\n{details}"
            record(self)
            return
        if stage != "summary":
            self.active.pop("translated", None)
        if stage != "translation":
            self.summary = ""
        self.dirty = False
        if online is None:
            with step("檢查 Ollama"):
                online = settings.model in get_ollama_models(settings.address)
            if not online:
                warn(OFFLINE)
        if not online:
            record(self)
            return
        segments = source.segments()
        base = (segments, settings.model, settings.address)
        if stage == "summary" or (settings.summarize and stage != "translation"):
            key = digest((base, settings.topic, settings.prompt))
            try:
                if stage != "auto" or key not in self.summaries:
                    progress(0.75, desc="生成筆記")
                    with step("生成筆記"):
                        self.summaries[key] = notes(segments, settings)
                else:
                    cached("生成筆記")
                self.summary = self.summaries[key]
            except IncompleteSummary as exc:
                self.summary = render_notes(
                    {
                        "final_summary": "⚠ 全片摘要未完成，已保留分段筆記。",
                        "chunk_notes": exc.notes,
                    }
                )
                warn(f"全片摘要失敗，已保留分段筆記 · {exc}")
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ) as exc:
                warn(f"筆記生成失敗：{exc}")
        if settings.target and stage != "summary":
            key = digest(("translation", base, settings.target))
            try:
                if stage != "auto" or key not in self.tracks:
                    with step("逐字稿翻譯"):
                        output = translate_segments(segments, settings, progress)
                        self.track("translated", key, output)
                else:
                    cached("逐字稿翻譯")
                self.active["translated"] = self.tracks[key]
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                warn(f"翻譯失敗：{exc}")

        record(self)

    def text(self, name):
        return self.active[name].read() if name in self.active else ""
