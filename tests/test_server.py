import io
import time
import unittest
import wave
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from whisper_server import server


class WhisperServerTest(unittest.TestCase):
    def test_queue_and_cache(self):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(b"\0" * 1600)
        ready = Event()
        release = Event()

        def inference(path, name, job):
            self.assertTrue(path.is_file())
            ready.set()
            release.wait(5)
            return [{"id": 1, "start": 0, "end": 0.05, "text": "test"}]

        with (
            TestClient(server.app) as client,
            patch.object(server, "transcribe", side_effect=inference) as model,
            patch.object(server, "TOKEN", "test"),
        ):
            self.assertEqual(client.get("/health").status_code, 401)
            client.headers["Authorization"] = "Bearer test"
            url = "/jobs?model=medium"
            self.assertEqual(client.post(url, content=b"invalid").status_code, 400)

            def submit(extra=""):
                return client.post(url + extra, content=audio.getvalue()).json()["id"]

            first = submit("&force=true")
            self.assertTrue(ready.wait(3))
            self.assertEqual(first, submit())
            self.assertIn("ja", client.get("/health").json()["languages"])
            japanese = submit("&language=ja&force=true")
            self.assertNotEqual(japanese, first)
            self.assertEqual(japanese, submit("&language=ja"))
            self.assertEqual(first, submit())
            second = submit("&force=true")
            self.assertEqual(client.get("/jobs/" + second).json()["state"], "queued")
            release.set()
            for _ in range(100):
                if not server.queue.unfinished_tasks:
                    break
                time.sleep(0.02)
            self.assertEqual(client.get("/jobs/" + first).json()["segments"][0]["text"], "test")
            self.assertEqual(submit(), second)
            self.assertEqual(model.call_count, 3)
            self.assertEqual(model.call_args_list[1].args[2]["language"], "ja")
            for call in model.call_args_list:
                self.assertFalse(call.args[0].exists())
