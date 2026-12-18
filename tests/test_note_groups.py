import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from core.guard import Budget, manage
from core.summarizer import summarize_chunks
from core.timing import execution


def point(key):
    return {"summary_points": [f"lesson {key}", f"details {key}"], "keywords": ["music"]}


def reply(data, reason="stop"):
    res = Mock()
    res.json.return_value = {"done_reason": reason, "message": {"content": json.dumps(data)}}
    return res


class NoteGroups(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"chunk_id": i + 11, "start": i * 1.5, "end": i * 1.5 + 1.5, "text": f"line {i}"}
            for i in range(9)
        ]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = SimpleNamespace(root=Path(tmp.name))
        self.free = 12000
        self.ram = 6000
        self.calls = []
        self.special = None

    def snapshot(self):
        return {"ram": self.ram, "gpus": [{"free": self.free, "total": 24000, "index": 0}]}

    def chat(self, address, payload, timeout, **kwargs):
        fmt = payload.get("format")
        if not fmt:
            self.calls.append("final")
            return reply("synthesis")
        if "summary_points" in fmt["properties"]:
            key = payload["messages"][1]["content"].strip().split()[-1]
            self.calls.append(key)
            return reply(point(key))
        keys = fmt["required"]
        self.calls.append(keys)
        if self.special:
            return self.special(keys)
        return reply({k: point(k) for k in reversed(keys)})

    def run_notes(self, mode="自動平衡"):
        api = Mock()
        api.json.return_value = {
            "models": [
                {
                    "name": "test-note",
                    "size": 5400 << 20,
                    "size_vram": 5400 << 20,
                    "context_length": 8192,
                }
            ]
        }
        with (
            patch("core.guard.snapshot", side_effect=self.snapshot),
            patch("core.guard.requests.get", return_value=api),
            patch("core.summarizer.chat", side_effect=self.chat),
            manage(Budget(mode)),
            execution(self.job, Mock()),
        ):
            return summarize_chunks(self.chunks, model_name="test-note", strict=True)

    def test_same_notes_fewer_calls(self):
        reference = self.run_notes("背景模式")
        self.assertEqual(len(self.calls), 10)
        self.calls.clear()
        result = self.run_notes()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(reference, result)
        self.assertEqual([n["chunk_id"] for n in result["chunk_notes"]], list(range(11, 20)))

    def test_partial_response_and_resume(self):
        self.chunks = self.chunks[:3]
        self.special = lambda keys: reply({"0": point("0"), "2": point("2")})
        with (
            patch("core.summarizer.request_note", side_effect=requests.ConnectionError()),
            self.assertRaises(ValueError),
        ):
            self.run_notes()
        self.calls.clear()
        result = self.run_notes()
        self.assertEqual(self.calls, ["1", "final"])
        self.assertEqual(result["chunk_notes"][2]["start"], 3)

    def test_truncation_disables_groups(self):
        self.special = lambda keys: reply({k: point(k) for k in keys}, "length")
        self.run_notes()
        self.assertEqual(self.calls[1:], [str(i) for i in range(9)] + ["final"])

    def test_no_group_when_tight(self):
        self.free = 2300
        self.run_notes()
        self.assertEqual(len(self.calls), 10)
        self.free = 12000
        self.ram = 1800
        self.calls.clear()
        self.run_notes()
        self.assertEqual(len(self.calls), 10)

    def test_pressure_after_first_group(self):
        def pressure(keys):
            self.ram = 1800
            return reply({k: point(k) for k in keys})

        self.special = pressure
        with patch("core.guard.time.monotonic", side_effect=range(0, 100000, 4)):
            self.run_notes()
        self.assertEqual(self.calls[1:], [str(i) for i in range(3, 9)] + ["final"])

    def test_large_input_stays_single(self):
        for chunk in self.chunks:
            chunk["text"] = "語" * 900 + chunk["text"]
        self.run_notes()
        self.assertEqual(len(self.calls), 10)

    def test_real_chat_path_starts_single_and_falls_back_on_disconnect(self):
        def lookup(url, **kwargs):
            item = {
                "name": "test-disconnect",
                "size": 5400 << 20,
                "size_vram": 5400 << 20,
                "context_length": 8192,
            }
            rows = [] if not self.calls and url.endswith("/ps") else [item]
            return Mock(json=Mock(return_value={"models": rows}))

        def post(url, json, **kwargs):
            if "format" in json and "summary_points" not in json["format"]["properties"]:
                self.calls.append("disconnect")
                raise requests.ConnectionError()
            return self.chat("", json, 300)

        with (
            patch("core.guard.snapshot", side_effect=self.snapshot),
            patch("core.guard.requests.get", side_effect=lookup),
            patch("core.ollama.requests.post", side_effect=post),
            manage(Budget()),
            execution(self.job, Mock()),
        ):
            result = summarize_chunks(self.chunks[:4], model_name="test-disconnect", strict=True)
        self.assertEqual(self.calls, ["0", "disconnect", "1", "2", "3", "final"])
        self.assertEqual(len(result["chunk_notes"]), 4)
