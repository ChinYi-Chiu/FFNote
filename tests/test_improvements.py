import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.library import Library
from core.ollama import chat
from core.pipeline import Pipeline, Settings, translate_segments
from core.resources import ffmpeg_options, limits
from core.runs import available, restore
from core.summarizer import summarize_chunks
from core.synthesis import compose


class BookmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root)
        self.a = self.lib.save("課程", "一", "甲")
        self.b = self.lib.save("課程", "二", "乙")
        self.c = self.lib.save("其他", "三", "丙")

    def test_delete_and_stale_confirmation(self):
        with self.assertRaises(ValueError):
            self.lib.deletion([], "全部資料夾")
        old = self.lib.deletion([self.a, self.b])
        self.lib.move([self.b], "其他")
        with self.assertRaises(ValueError):
            self.lib.delete(old)
        self.assertEqual(len(self.lib.index()[1]), 3)
        self.assertEqual(self.lib.delete(self.lib.deletion([self.a])), 1)
        plan = self.lib.deletion([], "其他")
        self.lib.save("其他", "四", "丁")
        with self.assertRaises(ValueError):
            self.lib.delete(plan)
        self.assertEqual(len(self.lib.index()[1]), 3)

    @patch("core.pipeline.get_ollama_models", return_value=["one"])
    @patch(
        "core.pipeline.run_transcription",
        return_value=([{"id": 1, "text": "內容", "start": 0, "end": 1}], None),
    )
    @patch("core.summarizer.chat")
    def test_partial_summary_survives_deletion(self, request, *_):
        request.return_value.json.side_effect = [
            {"message": {"content": json.dumps({"summary_points": ["細節 123"], "keywords": []})}},
            *[{"done_reason": "length", "message": {"content": "漏字"}}] * 2,
        ]
        file = self.root / "lecture.wav"
        file.touch()
        p = Pipeline(self.root)
        warn = Mock()
        p.run(str(file), "small", Settings(model="one", correct=False), Mock(), warn)
        warn.assert_called_once()
        self.assertIn("細節 123", p.summary)
        self.assertNotIn("漏字", p.summary)
        self.assertFalse(p.summaries)
        self.lib.save("課程", "課堂", p.summary)
        self.assertEqual(self.lib.delete(self.lib.deletion([], "課程")), 3)
        self.assertEqual(self.lib.read([self.c]), [("三", "丙")])
        restored = Pipeline(self.root)
        restore(restored, available(self.root)[0][1])
        self.assertEqual(restored.summary, p.summary)


class WorkloadTest(unittest.TestCase):
    @patch("core.pipeline.chat")
    def test_translation_batch(self, request):
        cues = [
            {"id": i, "start": i, "end": i + 0.25, "text": f"【甲】句子{i}", "speaker_label": True}
            for i in range(1, 25)
        ]

        def answer(address, payload, timeout):
            words = json.loads(payload["messages"][1]["content"])["cues"]
            self.assertNotIn("【甲】", str(words))
            response = Mock()
            values = {k: "line " + k for k in reversed(words) if k != "3"}
            response.json.return_value = {"message": {"content": json.dumps(values)}}
            return response

        request.side_effect = answer
        with patch("core.pipeline.translate", return_value="line 3") as retry:
            output = translate_segments(cues, Settings(model="one", target="英文"), Mock())
        retry.assert_called_once_with("句子3", "one", "英文", "")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(output, [dict(s, text="【甲】line " + str(s["id"])) for s in cues])

    @patch("core.summarizer.chat")
    def test_long_video(self, request):
        def answer(address, payload, timeout):
            response = Mock()
            self.assertIn("列出數字", payload["messages"][0]["content"])
            text = payload["messages"][1]["content"]
            if "format" in payload:
                content = json.dumps(
                    {"summary_points": ["測試條件" * 60 + text[-10:]], "keywords": []}
                )
            else:
                self.assertLess(len(text.encode()), 4700)
                content = "整合筆記"
            response.json.return_value = {"message": {"content": content}}
            return response

        request.side_effect = answer
        chunks = [{"chunk_id": i, "text": f"第{i}課", "start": i, "end": i + 1} for i in range(30)]
        result = summarize_chunks(chunks, prompt="列出數字", strict=True)
        self.assertGreater(request.call_count, 32)
        self.assertEqual(len(result["chunk_notes"]), 30)
        self.assertIn("第29課", str(result["chunk_notes"][-1]))

    def test_36_notes_stalled_reduction(self):
        for ctx in (4096, 8192):
            with self.subTest(ctx=ctx), patch("core.synthesis.context_size", return_value=ctx):
                calls = []

                def echo(address, payload, timeout, calls=calls, ctx=ctx):
                    calls.append(payload)
                    self.assertLess(len(calls), 170)
                    system, user = (m["content"] for m in payload["messages"])
                    self.assertLess(len((system + user).encode()), ctx)
                    self.assertIn("考前", system)
                    response = Mock()
                    response.json.return_value = {"message": {"content": user.split("\n", 1)[1]}}
                    return response

                notes = [
                    f"單元{i} " + "重要公式" * (100 if ctx == 4096 else 225) + f" 結尾{i}"
                    for i in range(36)
                ]
                answer, details = compose(notes, "考前複習", "數學", "", "demo", echo)
                self.assertIn("節錄", answer)
                self.assertEqual(details, notes)
                for i in range(36):
                    self.assertIn(f"單元{i} ", answer)

    def test_final_group_needs_no_extra_reduction(self):
        replies = iter(["a" * 2230, "b" * 2230, "完整摘要"])

        def generate(*args):
            response = Mock()
            response.json.return_value = {"message": {"content": next(replies)}}
            return response

        answer, details = compose(["a" * 2350, "b" * 2350], "摘要", "課程", "", "demo", generate)
        self.assertEqual(answer, "完整摘要")
        self.assertEqual(len(details), 2)

    def test_truncated_synthesis_retry(self):
        request = Mock()
        request.return_value.json.side_effect = [
            {"message": {"content": "cut"}, "done_reason": "length"},
            {"message": {"content": "完整"}},
        ]
        self.assertEqual(compose(["a"], "prompt", "topic", "", "one", request)[0], "完整")

    @patch("core.ollama.requests.post")
    def test_limits_scoped_to_local(self, post):
        payload = {"options": {"temperature": 0.2}}
        with limits(2, True):
            chat("", payload, 10)
            opts = post.call_args.kwargs["json"]["options"]
            self.assertEqual(opts, {"num_thread": 2, "num_gpu": 0, "temperature": 0.2})
            self.assertIn("2", ffmpeg_options())
            chat("http://192.168.1.41:11434", payload, 10)
            self.assertEqual(post.call_args.kwargs["json"], payload)
        chat("", payload, 10)
        self.assertEqual(post.call_args.kwargs["json"]["options"], {"temperature": 0.2})
        self.assertEqual(ffmpeg_options(), [])
