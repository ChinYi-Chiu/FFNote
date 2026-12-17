import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.library import Library, synthesize
from core.pipeline import Pipeline, Settings
from core.runs import available, restore
from core.series import playlist, run_series


class LibraryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.library = Library(self.root)

    def test_snapshots_and_folders(self):
        a = self.library.save("主題 A", "第一課", "原筆記")
        b = self.library.save("主題 B", "第一課", "另一份")
        other = Library(self.root)
        self.assertEqual(other.read([b, a]), [("第一課", "另一份"), ("第一課", "原筆記")])
        other.move([b], "主題 A")
        self.assertEqual(len(self.library.index("主題 A")[1]), 2)
        self.assertEqual(other.index("主題 B")[1], [])
        for folder, title, body in [
            ("全部資料夾", "課", "內文"),
            ("A", "課", " "),
            ("B", "", "摘要"),
        ]:
            with self.assertRaises(ValueError):
                other.save(folder, title, body)

    @patch("core.library.chat")
    def test_long_notes(self, chat):
        chat.return_value.json.return_value = {"message": {"content": "綜合重點"}}
        body = synthesize(
            [("第一課", "甲" * 8000), ("第二課", "乙")],
            "統整",
            "http://localhost",
            "model",
            Mock(),
            self.root,
        )
        self.assertGreaterEqual(chat.call_count, 4)
        self.assertIn("2. 第二課", body)
        self.assertIn("綜合重點", body)
        key = self.library.save("主題", "統整", body)
        self.assertEqual(self.library.read([key])[0][1], body)
        self.assertTrue(list(self.root.glob("timing-*.jsonl")))
        chat.return_value.json.return_value = {"message": {"content": ""}}
        with self.assertRaises(ValueError):
            synthesize([("一", "測試")], "統整", "", "model", Mock(), self.root)

    @patch("core.series.yt_dlp.YoutubeDL")
    def test_expand_playlist(self, ydl):
        extract = ydl.return_value.__enter__.return_value.extract_info
        extract.return_value = {"entries": [{"id": "12345678901"}, None, {"id": "abcdefghijk"}]}
        lines = playlist("https://www.youtube.com/watch?v=abcdefghijk&list=PL123")
        self.assertEqual(lines.splitlines()[0], "https://www.youtube.com/watch?v=12345678901")
        self.assertEqual(len(lines.splitlines()), 2)
        with self.assertRaises(ValueError):
            playlist("https://example.com/?list=PL123")

    def test_series(self):
        inputs = [self.root / n for n in ["a.wav", "missing.wav", "b.wav"]]
        inputs[0].touch()
        inputs[2].touch()
        cues = [{"start": 0.023, "end": 1.001, "text": "測試", "id": 1}]
        settings = Settings(model="one", target="英文")
        with (
            patch("core.series.Pipeline", side_effect=lambda: Pipeline(self.root)),
            patch("core.pipeline.run_transcription", return_value=(cues, None)) as whisper,
            patch("core.pipeline.correct_batch", return_value={}),
            patch("core.pipeline.get_ollama_models", return_value=["one"]),
            patch("core.pipeline.notes", return_value="課程內容"),
            patch("core.pipeline.translate", return_value="Test"),
            patch("core.series.synthesize", return_value="系列內容") as merge,
        ):
            result = list(
                run_series(
                    "\n".join(map(str, inputs)),
                    "small",
                    "",
                    settings,
                    "收藏",
                    True,
                    "總筆記",
                    self.library,
                    Mock(),
                )
            )
        self.assertEqual(whisper.call_count, 2)
        self.assertIn("失敗", result[-1][0])
        self.assertIn("2/3 部", result[-1][0])
        self.assertEqual(len(self.library.index("收藏")[1]), 3)
        self.assertEqual(len(merge.call_args.args[0]), 2)
        self.assertEqual(len(available(self.root)), 2)
        for _, key in available(self.root):
            p = Pipeline(self.root)
            restore(p, key)
            self.assertEqual(set(p.active), {"raw", "corrected", "translated"})
            self.assertEqual(p.summary, "課程內容")
            self.assertEqual(p.active["translated"].times, [(0.023, 1.001)])

    def test_automatic_collection_requires_notes(self):
        for folder, combine in [("課程", False), ("", True)]:
            with self.assertRaisesRegex(ValueError, "勾選總結"):
                list(
                    run_series(
                        "url",
                        "small",
                        "",
                        Settings(summarize=False),
                        folder,
                        combine,
                        "",
                        self.library,
                        Mock(),
                    )
                )
