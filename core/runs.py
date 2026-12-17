"""Run manifests reference editable tracks within the same session directory."""

import json
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from core.config import AUDIO_DIR, OUTPUT_DIR
from core.timing import step
from core.transcript import Track


@step("寫入執行紀錄")
def record(pipeline):
    path = pipeline.root / f"run-{uuid4().hex}.json"
    data = {
        "source": pipeline.source,
        "title": pipeline.media_title,
        "timing": pipeline.timing.name if pipeline.timing else None,
        "whisper": pipeline.whisper_name,
        "audio": Path(pipeline.audio[pipeline.source]).name
        if pipeline.source in pipeline.audio
        else "",
        "topic": pipeline.settings.topic,
        "model": pipeline.settings.model,
        "script": pipeline.settings.script,
        "summary": pipeline.summary,
        "diff": pipeline.diff,
        "tracks": {name: track.temp.parent.name for name, track in pipeline.active.items()},
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def available(root=OUTPUT_DIR):
    files = list(root.glob("session-*/run-*.json"))
    covered = set()
    choices = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            covered.add(path.parent / data["tracks"]["raw"] / "raw.temp.txt")
            title = data.get("title") or data["topic"] or data["source"] or "匯入稿"
            choices.append((path, f"{title[:52]} · {data.get('model') or '原稿'}"))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    for path in root.glob("session-*/*/raw.temp.txt"):
        if path not in covered:
            choices.append((path, "舊版原稿"))
    choices.sort(key=lambda item: item[0].stat().st_mtime_ns, reverse=True)
    return [
        (
            f"{datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M:%S} · {label} · {p.stem[-6:] if p.suffix == '.json' else p.parent.parent.name[-6:]}",
            str(p.relative_to(root)),
        )
        for p, label in choices
    ]


def parse_subtitles(text):
    cues = []

    def seconds(value):
        h, m, s = value.replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    text = text.strip().replace("\r\n", "\n")
    if text.startswith("["):
        for line in text.splitlines():
            match = re.fullmatch(r"\[([\d.]+)s -> ([\d.]+)s\]\s*(.*)", line)
            if not match:
                raise ValueError("TXT 需保留每行的 FFNote 時間標記。")
            a, b, words = match.groups()
            cues.append((float(a), float(b), words))
    else:
        for block in re.split(r"\n[ \t]*\n+", text):
            lines = block.splitlines()
            if len(lines) < 3 or " --> " not in lines[1]:
                raise ValueError("請匯入帶時間的 FFNote TXT 或 SRT。")
            a, b = lines[1].split(" --> ")
            cues.append((seconds(a), seconds(b), " ".join(lines[2:])))
    if not cues or any(not 0 <= a <= b for a, b, _ in cues):
        raise ValueError("字幕時間錯誤")
    return [{"id": i, "start": a, "end": b, "text": t} for i, (a, b, t) in enumerate(cues, 1)]


def restore(pipeline, selection=None, upload=None):
    root = pipeline.root.parent
    if upload:
        data = {"source": "", "topic": Path(upload).stem}
        tracks = {"raw": parse_subtitles(Path(upload).read_text(encoding="utf-8-sig"))}
    else:
        if not selection or selection not in {value for _, value in available(root)}:
            raise ValueError("請選擇有效的 Run。")
        path = root / selection
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf8"))
            folders = {name: path.parent / key for name, key in data["tracks"].items()}
        else:
            data = {}
            folders = {"raw": path.parent}
        tracks = {}
        for name, folder in folders.items():
            if name not in (
                "raw",
                "corrected",
                "translated",
            ) or not folder.resolve().is_relative_to(root.resolve()):
                raise ValueError("Run 路徑無效")
            text = (folder / f"{name}.temp.txt").read_text(encoding="utf8")
            original = folder / f"{name}.original.json"
            if original.exists():
                segments = json.loads(original.read_text(encoding="utf8"))
                labels = [f"[{s['start']:.1f}s -> {s['end']:.1f}s]" for s in segments]
                for s, words in zip(segments, Track.parse_lines(labels, text), strict=True):
                    s["text"] = words
                tracks[name] = segments
            else:
                tracks[name] = parse_subtitles(text)
    if not tracks.get("raw"):
        raise ValueError("找不到原始逐字稿")
    for name, segments in tracks.items():
        pipeline.active[name] = pipeline.track(name, uuid4().hex, segments)
    if data.get("timing") and re.fullmatch(r"timing-[a-f0-9]{32}\.jsonl", data["timing"]):
        pipeline.timing = path.parent / data["timing"]
    pipeline.media_title = data.get("title", "")
    pipeline.source = data.get("source", "")
    audio = AUDIO_DIR / Path(data.get("audio", "")).name
    if audio.suffix == ".wav" and audio.is_file():
        pipeline.audio[pipeline.source] = audio
    pipeline.whisper_name = data.get("whisper", "large-v3-turbo")
    pipeline.diff = data.get("diff", "")
    pipeline.summary = data.get("summary", "")
    return data


def restore_visible(pipeline, raw, corrected, translated, source, whisper, stage):
    """Browser history restores component values without restoring gr.State."""
    if pipeline.active or not raw or stage in ("full", "whisper"):
        return stage
    segments = parse_subtitles(raw)
    pipeline.source = source
    pipeline.whisper_name = whisper
    pipeline.active["raw"] = pipeline.track("raw", uuid4().hex, segments)
    if stage in ("summary", "translation", "downstream"):
        for name, text in (("corrected", corrected), ("translated", translated)):
            if text:
                words = pipeline.active["raw"].parse(text)
                cues = [dict(s, text=w) for s, w in zip(segments, words, strict=True)]
                pipeline.active[name] = pipeline.track(name, uuid4().hex, cues)
    return "correct_only" if stage == "auto" else stage


def note_runs(root=OUTPUT_DIR, selected=None):
    """Read only saved summary snapshots, without restoring media or editing Runs."""
    entries = {}
    for path in root.glob("session-*/run-*.json"):
        key = str(path.relative_to(root))
        if selected is not None and key not in selected:
            continue
        try:
            if not path.resolve().is_relative_to(root.resolve()):
                continue
            data = json.loads(path.read_text(encoding="utf8"))
            body = data.get("summary")
            if not isinstance(body, str) or not body.strip():
                continue
            title = data.get("title") or data.get("topic") or data.get("source") or "未命名影片"
            stamp = path.stat().st_mtime_ns
            entries[key] = (stamp, title, body)
        except (OSError, ValueError, AttributeError):
            continue
    if selected is not None:
        if any(key not in entries for key in selected):
            raise ValueError("找不到已選的筆記，請更新清單。")
        return [entries[key][1:] for key in dict.fromkeys(selected)]
    return [
        (
            f"{datetime.fromtimestamp(stamp / 1e9):%Y-%m-%d %H:%M} · {title[:64]} · {key[-11:-5]}",
            key,
        )
        for key, (stamp, title, _) in sorted(
            entries.items(), key=lambda pair: pair[1][0], reverse=True
        )
    ]
