import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from core.ollama import LOCAL, list_models, normalize_endpoint
from core.pipeline import Pipeline, Settings


class EndpointTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_endpoint(" "), LOCAL)
        for suffix in ("", "/", "/api/", "/api/tags", "/api/chat"):
            self.assertEqual(normalize_endpoint("lan:11434" + suffix), "http://lan:11434")
        self.assertEqual(normalize_endpoint("https://lan/ollama/api"), "https://lan/ollama")
        for url in ("ftp://lan", "http://user:pass@host", "http://lan:99999", "http://lan/?key=x"):
            with self.assertRaises(ValueError):
                normalize_endpoint(url)

    @patch("requests.get")
    def test_status(self, get):
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"models": []}
        self.assertEqual(list_models(), [])
        self.assertEqual(get.call_args.args[0], LOCAL + "/api/tags")
        get.return_value.json.return_value = {}
        with self.assertRaisesRegex(ValueError, "模型清單"):
            list_models("lan:11434")
        get.side_effect = requests.Timeout()
        with self.assertRaisesRegex(ValueError, "逾時"):
            list_models("lan:11434")

    @patch("core.pipeline.run_transcription")
    @patch("requests.post")
    @patch("requests.get")
    def test_all_nodes_follow_endpoint_and_cache_separately(self, get, post, whisper):
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"models": [{"name": "same"}]}
        whisper.return_value = ([{"id": 1, "start": 0, "end": 1, "text": "測試"}], None)
        post.return_value.json.side_effect = [
            {"message": {"content": content}}
            for content in [
                '{"1":""}',
                '{"summary_points":["重點"],"keywords":[]}',
                "摘要",
                '{"translation":"Test"}',
            ]
            * 2
        ]
        warn = Mock()
        with tempfile.TemporaryDirectory() as root:
            pipeline = Pipeline(Path(root))
            for host in ("first", "second", "first"):
                endpoint = "http://" + host + ":11434"
                pipeline.run(
                    __file__,
                    "small",
                    Settings(model="same", target="英文", address=endpoint),
                    Mock(),
                    warn,
                )
                self.assertEqual(get.call_args.args[0], endpoint + "/api/tags")
                self.assertIn("Test", pipeline.text("translated"))
                self.assertIn("摘要", pipeline.summary)
        warn.assert_not_called()
        whisper.assert_called_once()
        self.assertEqual(
            [call.args[0] for call in post.call_args_list],
            ["http://first:11434/api/chat"] * 4 + ["http://second:11434/api/chat"] * 4,
        )
