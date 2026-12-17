import json
import tempfile
import unittest
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from core.ollama import chat
from core.resilience import Control, export_csv, gate
from core.summarizer import summarize_chunks
from core.synthesis import compose
from core.timing import execution


def response(code=200, speed=100):
    r = requests.Response()
    r.status_code = code
    r._content = json.dumps(
        {"eval_count": speed, "eval_duration": 10**9, "message": {"content": "private"}}
    ).encode()
    return r


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = SimpleNamespace(root=Path(tmp.name))

    @patch("core.ollama.time.sleep")
    @patch("core.ollama.requests.post")
    def test_retry_and_export(self, post, sleep):
        post.side_effect = [requests.ConnectionError(), response(500), response()]
        with execution(self.job, Mock()):
            chat("https://remote.example", {"model": "modelA"}, 100)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_batch"], 128)
        with patch("core.resilience.OUTPUT_DIR", self.job.root):
            text = Path(export_csv([self.job.timing])).read_text(encoding="utf-8-sig")
        self.assertNotIn("remote.example", text)
        self.assertNotIn("private", text)
        self.assertIn("100.0", text)
        self.assertEqual(text.count("Ollama ·"), 3)
        post.side_effect = [response(401)]
        with self.assertRaises(requests.HTTPError):
            chat("", {}, 10)

    @patch("core.ollama.warn")
    @patch("core.ollama.requests.post")
    def test_drop(self, post, warn):
        post.side_effect = [response(200, v) for v in [200, 200, 210, 65, 180]]
        for _ in range(5):
            chat("http://example.org", {"model": "perf"}, 5)
        warn.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_batch"], 128)

    def test_pause(self):
        control = Control()
        started, finished = Event(), Event()

        def task():
            started.set()
            control.pause()
            gate()
            finished.set()
            yield 1

        thread = Thread(target=lambda: list(control.drive(task())), daemon=True)
        thread.start()
        self.assertTrue(started.wait(2))
        self.assertFalse(finished.wait(0.05))
        control.resume()
        thread.join(2)
        self.assertTrue(finished.is_set())

    def test_merge_resume(self):
        fn = Mock(side_effect=[response(), requests.ConnectionError(), response(), response()])
        for i in range(2):
            with execution(self.job, Mock()):
                try:
                    compose(["a" * 3000, "b" * 3000], "system", "topic", "", "m", fn)
                except requests.ConnectionError:
                    self.assertEqual(i, 0)
        self.assertEqual(fn.call_count, 4)

    @patch("core.summarizer.request_note")
    def test_segment_resume(self, call):
        data = {"summary_points": ["ok"]}
        call.side_effect = [data, requests.ConnectionError(), data]
        chunks = [{"start": i, "end": i + 1, "chunk_id": i, "text": str(i)} for i in [1, 2]]
        with self.assertRaises(ValueError), execution(self.job, Mock()):
            summarize_chunks(chunks, strict=True)
        with execution(self.job, Mock()), patch("core.summarizer.compose", return_value=("ok", [])):
            summarize_chunks(chunks, strict=True)
        self.assertEqual(call.call_count, 3)
        self.assertFalse(list(self.job.root.rglob("*.json")))

    def test_retry_same_series_only(self):
        from core.pipeline import Settings
        from core.series import retry_merge, run_series

        control = Control()
        library = Mock()
        pipeline = Mock(summary="notes", media_title="title", active=["raw"])
        with (
            patch("core.series.Pipeline", return_value=pipeline),
            patch(
                "core.series.synthesize", side_effect=[requests.ConnectionError(), "done"]
            ) as merge,
        ):
            list(
                control.drive(
                    run_series(
                        "a\nb", "small", "", Settings(model="m"), "", True, "title", library, Mock()
                    )
                )
            )
            result = list(retry_merge(control, library, Mock()))
        self.assertEqual(result[-1][1], "done")
        self.assertEqual(pipeline.run.call_count, 2)
        self.assertEqual(merge.call_args_list[0].args[0], merge.call_args_list[1].args[0])
        self.assertIsNone(control.pending)

    @patch("core.series.shutil.disk_usage", return_value=SimpleNamespace(free=2**31))
    @patch("core.series.memory", return_value=4096)
    def test_prefetch(self, memory, disk):
        from core.pipeline import Settings
        from core.series import run_series

        pipeline = Mock(root=self.job.root, summary="", media_title="title", active=["raw"])
        pipeline.run.side_effect = lambda *a, **kw: pipeline.on_audio_ready()
        with (
            patch("core.series.Pipeline", return_value=pipeline),
            patch("core.series.download_youtube_audio") as download,
        ):
            for free in [4096, 256]:
                memory.return_value = free
                list(
                    Control().drive(
                        run_series(
                            "a\nhttps://example.org/b",
                            "small",
                            "",
                            Settings(model="m"),
                            "",
                            False,
                            "",
                            Mock(),
                            Mock(),
                        )
                    )
                )
        download.assert_called_once_with("https://example.org/b")
        self.assertEqual(pipeline.prefetched, download.return_value)
