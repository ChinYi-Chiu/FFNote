import unittest
from unittest.mock import Mock, patch

import requests

from core.remote_whisper import WhisperError, poll_job


def response(state, status=200):
    result = Mock(status_code=status, text=state)
    result.json.return_value = {
        "state": state,
        "segments": [{"start": 0, "end": 1, "text": "測試"}],
    }
    return result


@patch("core.remote_whisper.time.sleep")
class PollingTest(unittest.TestCase):
    def setUp(self):
        self.client = Mock()

    def poll(self):
        return poll_job(self.client, "http://server:8000", "", "abc", Mock())

    def test_recovers_same_job(self, sleep):
        self.client.request.side_effect = [
            requests.ConnectTimeout(),
            requests.ReadTimeout(),
            response("running"),
            response("busy", 503),
            response("done"),
        ]
        self.assertEqual(self.poll()[0]["text"], "測試")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4, 1, 2])
        for call in self.client.request.call_args_list:
            self.assertEqual(call.args, ("GET", "http://server:8000/jobs/abc"))

    def test_permanent_error(self, sleep):
        for status in (401, 404):
            self.client.request.return_value = response("invalid", status)
            with self.assertRaisesRegex(ValueError, str(status)):
                self.poll()
        sleep.assert_not_called()

    def test_bounded_failure(self, sleep):
        self.client.request.side_effect = requests.ConnectTimeout()
        with self.assertRaisesRegex(WhisperError, "/jobs/abc"):
            self.poll()
        self.assertEqual(sleep.call_count, 6)
