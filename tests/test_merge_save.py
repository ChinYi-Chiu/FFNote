import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
from core.library import ROOT, Library


class MergeSaveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.library = Library(self.root)
        self.a, self.b, self.c, self.d, self.e = [
            self.library.save(folder, f"單元{i}", f"來源內容{i}")
            for i, folder in enumerate(("課程", "課程", ROOT, ROOT, "其他"))
        ]
        self.body = "# 總筆記\n\n完整摘要\n\n## 來源筆記\n來源\n\n## 分組重點\n完整細節"
        self.enterContext(patch.object(app, "library", self.library))
        self.generate = self.enterContext(patch.object(app, "synthesize", return_value=self.body))
        self.enterContext(patch.object(app.gr, "Warning"))

    def confirm(self, plan, folder):
        return app.merge_bookmarks(
            plan,
            folder,
            "",
            None,
            "model",
            "進階版",
            "",
            "",
            "",
            "",
            0,
            False,
            "自動平衡",
            0,
            1536,
            1536,
            False,
        )

    def test_default_override_and_reopen(self):
        original = self.library.catalog()["notes"]
        keys = [n["id"] for n in original]
        sources = self.library.read(keys)
        for i, (selected, default, target) in enumerate(
            [
                ([self.b, self.a], "課程", "課程"),
                ([self.c, self.d], ROOT, ROOT),
                ([self.a, self.e], ROOT, ROOT),
                ([self.a, self.c], ROOT, ROOT),
                ([self.a, self.b], "課程", "其他"),
            ]
        ):
            with self.subTest(selected=selected, target=target):
                title = f"測試{i}"
                plan, _, _, order, dropdown = app.prepare_merge([], selected, title)
                self.assertEqual(dropdown["value"], default)
                items = self.library.read(selected)
                self.assertLess(order.index(items[0][0]), order.index(items[1][0]))
                _, _, _, preview, pending, status, retry = self.confirm(plan, target)
                self.assertEqual(self.generate.call_args.args[0], items)
                self.assertEqual(preview, self.body)
                self.assertIsNone(pending)
                self.assertFalse(retry["visible"])
                self.assertEqual(status, f"已儲存至：{target}")
                reopened = Library(self.root)
                rows = reopened.catalog()["notes"]
                saved = [n["id"] for n in rows if n["title"] == title and n["folder"] == target]
                self.assertEqual(reopened.read(saved), [(title, self.body)])
                self.assertEqual(rows[-len(original) :], original)
                self.assertEqual(reopened.read(keys), sources)

    def test_run_and_cancel(self):
        with patch.object(app, "note_runs", return_value=[("歷史", "內容")]):
            _, _, _, order, dropdown = app.prepare_merge(["run"], [self.a], "合併")
        self.assertEqual(dropdown["value"], ROOT)
        self.assertLess(order.index("歷史"), order.index("單元"))
        self.assertIsNone(app.cancel_merge()[0])
        self.generate.assert_not_called()
        self.assertEqual(len(self.library.catalog()["notes"]), 5)

    def test_retry_without_generation_or_duplicate(self):
        plan = app.prepare_merge([], [self.a, self.b], "合併")[0]
        with patch.object(self.library, "save", side_effect=OSError("磁碟已滿")):
            _, _, _, preview, pending, status, retry = self.confirm(plan, "課程")
        self.assertEqual(preview, self.body)
        self.assertIn("彙整完成，但儲存失敗", status)
        self.assertNotIn("已儲存至", status)
        self.assertTrue(retry["visible"])
        self.assertEqual(len(self.library.catalog()["notes"]), 5)
        for _ in range(2):
            self.assertEqual(app.store_merge(pending)[1], "已儲存至：課程")
        self.generate.assert_called_once()
        self.assertEqual(len(self.library.catalog()["notes"]), 6)
        self.assertEqual(self.library.read([pending[0]]), [("合併", self.body)])
