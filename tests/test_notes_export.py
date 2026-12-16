import re
import shutil
import subprocess
import unittest

from core.notes_export import render_pdf, select_notes

SUMMARY = "# 📝 全片摘要\n\n## 向量空間\n\n---\n\n線性代數的重點。"
PARTS = "# 🧩 分段詳細筆記\n\n#### ⏱️ [0.0s - 10.0s] Chunk 1\n- 行列式\n\n**關鍵字**: 矩陣"
NOTES = SUMMARY + "\n\n---\n" + PARTS


class NotesExportTest(unittest.TestCase):
    def test_scopes(self):
        self.assertEqual(select_notes(NOTES, "整份輸出"), NOTES)
        self.assertEqual(select_notes(NOTES, "只輸出重點整理"), SUMMARY + "\n")
        self.assertEqual(select_notes(NOTES, "只輸出分段筆記"), PARTS)
        windows = NOTES.replace("\n", "\r\n")
        self.assertEqual(select_notes(windows, "只輸出分段筆記"), PARTS.replace("\n", "\r\n"))

    def test_missing_content(self):
        with self.assertRaisesRegex(ValueError, "尚無筆記"):
            select_notes(" ", "整份輸出")
        with self.assertRaisesRegex(ValueError, "找不到"):
            select_notes(SUMMARY, "只輸出分段筆記")

    def test_multipage_pdf(self):
        data = render_pdf(NOTES + "\n\n" + "- 測試長篇筆記\n" * 100 + "\n最後結論")
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertGreater(len(re.findall(rb"/Type\s*/Page\b", data)), 1)
        if shutil.which("pdftotext"):
            text = subprocess.check_output(["pdftotext", "-", "-"], input=data).decode()
            for term in ("線性代數", "行列式", "最後結論"):
                self.assertIn(term, text)
