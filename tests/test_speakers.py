import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from core.pipeline import Pipeline, Settings
from core.runs import available, restore
from core.speakers import names, split_label


class SpeakerTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(names("甲，乙"), ("甲", "乙"))
        for value in ["A", "A,A", "A,【B】", "A,待確認"]:
            with self.assertRaises(ValueError):
                names(value)
        self.assertEqual(split_label({"text": "【片頭】題目"}), ("", "【片頭】題目"))

    def test_audio_through_tracks(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        audio = root / "talk.wav"
        with wave.open(str(audio), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            for hz in [120, 250, 120, 250]:
                f.writeframes(
                    (12000 * np.sin(np.arange(16000) * hz * 2 * np.pi / 16000))
                    .astype("<i2")
                    .tobytes()
                )
        p = Pipeline(root)
        cues = [{"id": i + 1, "start": i, "end": i + 1, "text": "原文"} for i in range(4)]
        with (
            patch("core.pipeline.get_ollama_models", return_value=["one"]),
            patch("core.pipeline.run_transcription", return_value=(cues, None)) as whisper,
            patch("core.pipeline.correct_batch", return_value={}) as correct,
            patch("core.pipeline.notes", return_value="重點") as notes,
            patch("core.pipeline.translate_batch", return_value={}),
            patch("core.pipeline.translate", return_value="text") as translate,
        ):
            for pair in [("甲", "乙"), ("王", "李")]:
                p.run(
                    str(audio),
                    "small",
                    Settings(model="one", target="英文", speakers=pair),
                    Mock(),
                    Mock(),
                )
            whisper.assert_called_once()
            self.assertEqual(correct.call_args.args[0]["1"], "原文")
            self.assertEqual(translate.call_args.args[0], "原文")
            self.assertEqual(notes.call_args.args[0][1]["text"], "【李】原文")
        restored = Pipeline(root)
        restore(restored, available(root)[0][1])
        for track in restored.active.values():
            self.assertEqual(
                [split_label(s)[0] for s in track.segments()], ["【王】", "【李】"] * 2
            )
            self.assertIn("【王】", Path(track.export()).read_text(encoding="utf-8-sig"))
            self.assertEqual(track.times, [(i, i + 1) for i in range(4)])
