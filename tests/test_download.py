import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yt_dlp.utils import DownloadError

from core.transcriber import download_youtube_audio


class DownloadTest(unittest.TestCase):
    @patch("core.transcriber.yt_dlp.YoutubeDL")
    def test_retry_format_and_use_actual_file(self, ydl):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "shBA26Le7LM.wav").write_bytes(b"old")
            media = root / "shBA26Le7LM.source.webm"
            media.write_bytes(b"audio")
            extract = ydl.return_value.__enter__.return_value.extract_info
            extract.side_effect = [
                DownloadError("Requested format is not available"),
                {"id": "shBA26Le7LM", "requested_downloads": [{"filepath": str(media)}]},
            ]
            result = download_youtube_audio("https://youtu.be/shBA26Le7LM")
            self.assertEqual(result["source_file"], media)
            self.assertEqual(extract.call_count, 2)
            self.assertNotIn("extractor_args", ydl.call_args_list[0].args[0])
            self.assertIn("extractor_args", ydl.call_args_list[1].args[0])

    @patch("core.transcriber.yt_dlp.YoutubeDL")
    def test_no_audio(self, ydl):
        extract = ydl.return_value.__enter__.return_value.extract_info
        extract.side_effect = DownloadError("Requested format is not available")
        with self.assertRaisesRegex(ValueError, "音訊格式"):
            download_youtube_audio("https://youtu.be/shBA26Le7LM")
        self.assertEqual(extract.call_count, 2)

    @patch("core.transcriber.yt_dlp.YoutubeDL")
    def test_unrelated_failure(self, ydl):
        extract = ydl.return_value.__enter__.return_value.extract_info
        extract.side_effect = DownloadError("Private video")
        with self.assertRaisesRegex(ValueError, "Private video"):
            download_youtube_audio("https://youtu.be/shBA26Le7LM")
        extract.assert_called_once()
