"""Editable text is indexed by Whisper cue. Timing never comes from an editor or LLM."""

import json
from datetime import datetime, timezone
from pathlib import Path


def timestamp(seconds):
    minutes, ms = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{ms // 1000:02},{ms % 1000:03}"


class Track:
    def __init__(self, directory: Path, name, segments):
        directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.speaker_labels = any(s.get("speaker_label") for s in segments)
        self.times = [(s["start"], s["end"]) for s in segments]
        self.labels = [f"[{a:.1f}s -> {b:.1f}s]" for a, b in self.times]
        self.temp = directory / f"{name}.temp.txt"
        self.log = directory / f"{name}.jsonl"
        self.undo = []
        self.redo = []
        original = directory / f"{name}.original.json"
        with original.open("x", encoding="utf8") as f:
            json.dump(segments, f, ensure_ascii=False)
        self._write([s["text"] for s in segments])

    def _write(self, texts):
        content = "\n".join(
            f"{label} {text}" for label, text in zip(self.labels, texts, strict=True)
        )
        draft = self.temp.with_suffix(".new")
        draft.write_text(content, encoding="utf8")
        draft.replace(self.temp)

    def parse(self, content):
        return self.parse_lines(self.labels, content)

    @staticmethod
    def parse_lines(labels, content):
        lines = content.replace("\r\n", "\n").rstrip("\n").split("\n")
        if len(lines) != len(labels) or any(
            not (line == label or line.startswith(label + " "))
            for line, label in zip(lines, labels)
        ):
            raise ValueError("請保留原有時間標記和行數，每段一行。")
        return [line[len(label) :].strip() for line, label in zip(lines, labels)]

    def read(self):
        return self.temp.read_text(encoding="utf8")

    def segments(self):
        return [
            {
                "id": i,
                "start": a,
                "end": b,
                "text": text,
                **({"speaker_label": True} if self.speaker_labels else {}),
            }
            for i, ((a, b), text) in enumerate(zip(self.times, self.parse(self.read())), 1)
        ]

    def edit(self, content, action="edit"):
        before = self.parse(self.read())
        after = self.parse(content)
        if action == "edit":
            delta = [(i, a, b) for i, (a, b) in enumerate(zip(before, after)) if a != b]
            if not delta:
                return False
            self.undo.append(delta)
            self.redo.clear()
        else:
            source, dest = (self.undo, self.redo) if action == "undo" else (self.redo, self.undo)
            if not source:
                return False
            delta = source.pop()
            dest.append(delta)
            after = before.copy()
            for i, old, new in delta:
                after[i] = old if action == "undo" else new
        self._write(after)
        with self.log.open("a", encoding="utf8") as f:
            entry = {
                "time": datetime.now(timezone.utc).isoformat(),
                "action": action,
                "changes": [
                    {"cue": i + 1, "before": before[i], "after": after[i]} for i, _, _ in delta
                ],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True

    def export(self):
        path = self.temp.with_name(self.name + ".srt")
        with path.open("w", encoding="utf-8-sig", newline="\r\n") as f:
            for s in self.segments():
                f.write(
                    f"{s['id']}\n{timestamp(s['start'])} --> {timestamp(s['end'])}\n{s['text']}\n\n"
                )
        return str(path)
