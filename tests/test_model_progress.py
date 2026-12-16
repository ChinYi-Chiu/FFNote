import io
import unittest
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError

from core.remote_whisper import WhisperError, remote_transcribe
from whisper_server.model_download import model_path


class ProgressTest(unittest.TestCase):
    @patch("huggingface_hub.snapshot_download")
    def test_download(self, snapshot):
        def download(repo, **options):
            if options.get("local_files_only"):
                raise LocalEntryNotFoundError("not cached")
            with options["tqdm_class"](total=2097152, unit="B", file=io.StringIO()) as monitor:
                monitor.update(1048576)
            return "folder"

        snapshot.side_effect = download
        events = []
        self.assertEqual(model_path("small", events.append), "folder")
        self.assertIn("1.0 MiB / 2.0 MiB", events[-1])

    @patch("core.remote_whisper.request", return_value={"models": ["small"]})
    def test_old_server(self, request):
        with self.assertRaisesRegex(WhisperError, "更新"):
            remote_transcribe("audio", "small", "http://localhost", "", "", language="ja")
        request.assert_called_once()
