import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from core import remote_whisper as remote


class UploadTest(unittest.TestCase):
    def test_sample_continuity_and_quiet_cut(self):
        rate = remote.RATE
        samples = b"\x00\x10" * (15 * rate) + bytes(2 * rate) + b"\x00\x10" * (26 * rate)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", ""))
                audio.writeframes(samples)
            self.assertEqual(list(remote.wav_parts(path)), [(path, 0, 1)])
            recovered = bytearray()
            offsets = []

            def submit(session, part, address, token, name, force, progress):
                self.assertTrue(force)
                offsets.append(len(recovered) / (2 * rate))
                with wave.open(str(part), "rb") as audio:
                    recovered.extend(audio.readframes(audio.getnframes()))
                if len(offsets) == 2:
                    return []
                return [{"id": 1, "start": 0.125, "end": 0.5, "text": "測試"}]

            with (
                patch.object(remote, "UPLOAD_LIMIT", 40 * rate + 100),
                patch.object(remote, "PART_FRAMES", 20 * rate),
                patch.object(remote, "submit_part", side_effect=submit),
            ):
                cues = remote.remote_transcribe(
                    path, "medium", "http://localhost:8000", "", Mock(), True
                )
            self.assertEqual(recovered, samples)
            self.assertEqual(len(offsets), 3)
            self.assertTrue(15 < offsets[1] < 16)
            self.assertEqual([cue["id"] for cue in cues], [1, 2])
            self.assertEqual(cues[-1]["start"], offsets[2] + 0.125)
            self.assertEqual(cues[-1]["end"], offsets[2] + 0.5)
