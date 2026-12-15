import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.pipeline import Pipeline, Settings
from core.runs import available, restore, restore_visible


class RunsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = Pipeline(self.root)
        self.settings = Settings(model="gemma4:e4b", target="英文")
        self.audio = self.root / "local.wav"
        self.audio.touch()
        for name, value in {
            "get_ollama_models": ["gemma4:e4b", "other"],
            "run_transcription": (
                [{"id": 1, "start": 0.123, "end": 2.456, "text": "第一集"}],
                None,
            ),
            "correct_batch": {},
            "notes": "摘要",
            "translate": "Episode",
            "download_youtube_audio": {"id": "abc", "source_file": "original"},
            "convert_to_wav": self.audio,
        }.items():
            mock = patch("core.pipeline." + name, return_value=value)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)

    def execute(self, stage, source=None):
        self.p.run(str(source or self.audio), "medium", self.settings, Mock(), Mock(), stage)

    def test_restart_without_audio(self):
        self.execute("auto")
        self.p.active["raw"].edit(self.p.text("raw").replace("一", "二"))
        self.audio.unlink()
        self.p = Pipeline(self.root)
        restore(self.p, available(self.root)[0][1])
        self.settings = Settings(model="other")
        for _ in range(2):
            self.execute("correct_only", "https://example.org/does-not-exist")
        self.assertEqual(self.correct_batch.call_count, 3)
        self.assertEqual(self.correct_batch.call_args.args[:2], ({"1": "第二集"}, "other"))
        self.assertEqual(self.p.active["corrected"].times, [(0.123, 2.456)])
        self.run_transcription.assert_called_once()
        self.download_youtube_audio.assert_not_called()
        self.notes.assert_called_once()
        self.translate.assert_called_once()

    def test_replay_stages(self):
        url = "https://example.org/video"
        for stage in ("auto", "summary", "translation", "downstream"):
            self.execute(stage, url)
        self.assertEqual(self.notes.call_count, 3)
        self.assertEqual(self.translate.call_count, 3)
        self.correct_batch.assert_called_once()
        self.execute("whisper", url)
        self.download_youtube_audio.assert_called_once()
        self.execute("full", url)
        self.assertEqual(self.run_transcription.call_count, 3)
        self.assertEqual(self.download_youtube_audio.call_count, 2)

    def test_import(self):
        file = self.root / "raw.srt"
        file.write_text("1\n00:00:01,123 --> 00:00:02,232\n你好\n", encoding="utf8")
        restore(self.p, upload=file)
        self.execute("correct")
        self.assertEqual(self.p.active["corrected"].times, [(1.123, 2.232)])
        self.run_transcription.assert_not_called()

    def test_remote_selection(self):
        self.settings = Settings(whisper_address="http://server:8000", model="other")
        with patch(
            "core.pipeline.remote_transcribe", return_value=self.run_transcription.return_value[0]
        ) as remote:
            for stage in ("auto", "auto", "correct", "whisper"):
                self.execute(stage)
            self.assertEqual(remote.call_count, 2)
            self.assertTrue(remote.call_args.args[-1])
        self.run_transcription.assert_not_called()

    def test_browser_history_without_backend_state(self):
        stage = restore_visible(
            self.p, "[0.0s -> 0.7s] 第二集\n[0.7s -> 3.2s] 香菇", "", "", "", "medium", "auto"
        )
        self.assertEqual(stage, "correct_only")
        self.execute(stage, "https://example.org/old-url")
        self.assertIn("第二集", self.p.text("corrected"))
        self.notes.assert_not_called()
        self.translate.assert_not_called()
        self.run_transcription.assert_not_called()
        self.download_youtube_audio.assert_not_called()

    def test_browser_history_downstream(self):
        stage = restore_visible(
            self.p, "[0.0s -> 0.7s] 第二集", "[0.0s -> 0.7s] 第一集", "", "", "medium", "summary"
        )
        self.execute(stage)
        self.assertEqual(self.notes.call_args.args[0][0]["text"], "第一集")
        self.correct_batch.assert_not_called()
        self.run_transcription.assert_not_called()

    def test_missing_model_keeps_tracks(self):
        self.execute("auto")
        before = self.p.text("corrected")
        self.get_ollama_models.return_value = []
        with self.assertRaisesRegex(ValueError, "無可用"):
            self.execute("correct_only")
        self.assertEqual(self.p.text("corrected"), before)
