import unittest
from unittest.mock import patch

from core.summarizer import parse_note, summarize_chunks


class NoteTest(unittest.TestCase):
    def test_mixed_backslashes(self):
        content = r'{"summary_points":["\alpha + \lambda", "C:\Users\Jack", "\\beta", "a\nb", "\u4e2d", "\"OK\""]}'
        self.assertEqual(
            parse_note(content)["summary_points"],
            [r"\alpha + \lambda", r"C:\Users\Jack", r"\beta", "a\nb", "中", '"OK"'],
        )

    def test_valid_escapes(self):
        self.assertEqual(
            parse_note(r'{"summary_points":["\\alpha", "\\\\server"]}')["summary_points"],
            [r"\alpha", r"\\server"],
        )

    @patch("core.summarizer.chat")
    def test_retry_only_failed_chunk(self, chat):
        chat.return_value.json.side_effect = [
            {"message": {"content": value}}
            for value in (
                r'{"summary_points":["\alpha"]}',
                '{"summary_points":',
                '{"summary_points":["重點"]}',
                r"摘要 \alpha",
            )
        ]
        chunks = [{"chunk_id": i, "text": "test", "start": i, "end": i + 1} for i in (1, 2)]
        result = summarize_chunks(chunks, strict=True)
        self.assertEqual(result["final_summary"], r"摘要 \alpha")
        self.assertEqual(len(result["chunk_notes"]), 2)
        payloads = [call.args[1] for call in chat.call_args_list]
        self.assertEqual(payloads[1]["messages"], payloads[2]["messages"])
        self.assertEqual(payloads[2]["format"], "json")
        self.assertNotIn("format", payloads[-1])

    @patch("core.summarizer.chat")
    def test_bounded_failure(self, chat):
        chat.return_value.json.return_value = {"message": {"content": "{}"}}
        with self.assertRaisesRegex(ValueError, "第 7 段"):
            summarize_chunks([{"chunk_id": 7}], strict=True)
        self.assertEqual(chat.call_count, 2)
