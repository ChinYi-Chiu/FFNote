import io
import unittest
import wave
from importlib.util import find_spec


@unittest.skipUnless(find_spec("faster_whisper"), "Remote-only client")
class DecodeTest(unittest.TestCase):
    def test_whisper_decodes_pcm_wav(self):
        from faster_whisper.audio import decode_audio

        audio = io.BytesIO()
        with wave.open(audio, "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", ""))
            writer.writeframes(b"\x00\x40" * 16000)
        audio.seek(0)
        samples = decode_audio(audio)
        self.assertEqual(samples.shape, (16000,))
        self.assertAlmostEqual(float(samples[0]), 0.5)
