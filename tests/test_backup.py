import re
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.backup import export_library, import_library
from core.bookmarks import routes
from core.library import ROOT, Library


class BackupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Library(Path(tmp.name))
        target = Path(tmp.name) / "other"
        target.mkdir()
        self.target = Library(target)
        self.source.change_folder("課程")
        self.source.change_folder("線代", "課程")
        self.source.change_folder("空資料夾", "線代")
        self.key = self.source.save("線代", "向量", r"**範例** $\vec{x}$")
        self.source.save(ROOT, "根目錄筆記", "第一行\n第二行")
        self.data = export_library(self.source)

    def test_roundtrip(self):
        self.assertEqual(
            import_library(self.target, self.data), {"added": 2, "folders": 3, "skipped": 0}
        )
        self.assertEqual(export_library(self.target), self.data)
        self.assertEqual(import_library(self.target, self.data)["skipped"], 2)
        self.assertEqual(export_library(self.target), self.data)

    def test_conflicting_notes_and_folders(self):
        self.target.change_folder("線代")
        import_library(self.target, self.data)
        self.target.rename(self.key, "本機修改")
        self.assertEqual(import_library(self.target, self.data)["added"], 1)
        self.assertEqual(import_library(self.target, self.data)["added"], 0)
        db = export_library(self.target)
        self.assertEqual(db["folders"]["線代"], ROOT)
        self.assertEqual(db["folders"]["線代（匯入 1）"], "課程")
        self.assertEqual(db["folders"]["空資料夾"], "線代（匯入 1）")
        self.assertEqual({r["title"] for r in db["notes"]}, {"向量", "本機修改", "根目錄筆記"})

    def test_invalid_archives_do_not_modify_library(self):
        self.target.save(ROOT, "保留", "已有內容")
        before = export_library(self.target)
        for change in [
            {"version": 2},
            {"folders": {"甲": "乙", "乙": "甲"}},
            {"folders": {"甲": "不存在"}},
            {"notes": [*self.data["notes"], {}]},
            {"notes": self.data["notes"] * 2},
        ]:
            with self.assertRaises(ValueError):
                import_library(self.target, {**self.data, **change})
            self.assertEqual(export_library(self.target), before)

    def test_routes(self):
        with TestClient(FastAPI(routes=routes(self.source, {}))) as client:
            for action in ("export", "check-import", "import"):
                self.assertEqual(client.post("/bookmarks/" + action, json={}).status_code, 403)
            page = client.get("/bookmarks").text
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]
            data = client.post("/bookmarks/export", json={}).json()
            self.assertEqual(data, self.data)
            self.assertEqual(client.post("/bookmarks/check-import", json=data).json()["notes"], 2)
            self.assertEqual(client.post("/bookmarks/import", json=data).json()["skipped"], 2)
            self.assertEqual(client.post("/bookmarks/import", json={}).status_code, 400)
