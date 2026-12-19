import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.bookmarks import routes
from core.library import ROOT, Library, suggest_order
from core.runs import note_runs


class BookmarkPageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root)

    def test_old_notes_and_empty_folders(self):
        db = sqlite3.connect(self.lib.path)
        db.execute(
            "CREATE TABLE notes(id TEXT PRIMARY KEY,folder TEXT,title TEXT,body TEXT,created TEXT)"
        )
        db.execute("INSERT INTO notes VALUES('id','舊分類','舊筆記','原文','日期')")
        db.commit()
        db.close()
        self.assertEqual(self.lib.catalog()["folders"], {"舊分類": ROOT})
        self.lib.change_folder("子分類", "舊分類")
        self.lib.change_folder("課程", previous="舊分類")
        self.assertEqual(self.lib.catalog()["folders"]["子分類"], "課程")
        self.assertEqual(self.lib.index("課程")[1][0][1], "id")
        self.assertEqual(self.lib.read(["id"]), [("舊筆記", "原文")])
        self.lib.move(["id"], "")
        self.assertEqual(self.lib.index(ROOT)[1][0][1], "id")
        self.assertIn("子分類", Library(self.root).catalog()["folders"])

    def test_tree_safety(self):
        self.lib.change_folder("課程")
        self.lib.change_folder("期中", "課程")
        self.lib.change_folder("小考", "期中")
        self.lib.save("小考", "考題", "甲")
        key = self.lib.save("", "收藏", "乙")
        with self.assertRaises(ValueError):
            self.lib.change_folder("課程", "小考", "課程")
        with self.assertRaises(ValueError):
            self.lib.folder_plan(ROOT)
        with self.assertRaises(ValueError):
            self.lib.change_folder("新名", previous=ROOT)
        plan = self.lib.folder_plan("課程")
        self.assertEqual(len(plan["folders"]), 3)
        self.lib.save("期中", "新增", "丙")
        with self.assertRaises(ValueError):
            self.lib.folder_plan("課程", plan)
        self.assertEqual(len(self.lib.index()[1]), 3)
        self.lib.folder_plan("課程", self.lib.folder_plan("課程"))
        self.assertEqual(self.lib.catalog()["folders"], {})
        self.assertEqual(self.lib.read([key]), [("收藏", "乙")])

    def test_history_snapshot_selection(self):
        session = self.root / "session-abc"
        session.mkdir()
        for name, text in [("a", "第一份"), ("b", "第二份"), ("c", " ")]:
            (session / f"run-{name}.json").write_text(
                json.dumps({"title": name, "summary": text}), encoding="utf8"
            )
        (session / "run-broken.json").write_text("{", encoding="utf8")
        choices = {label.split(" · ")[1]: key for label, key in note_runs(self.root)}
        self.assertEqual(set(choices), {"a", "b"})
        self.assertEqual(
            note_runs(self.root, [choices["b"], choices["a"]]), [("b", "第二份"), ("a", "第一份")]
        )
        with self.assertRaises(ValueError):
            note_runs(self.root, ["../data.json"])

    @patch("core.bookmarks.list_models", return_value=["demo"])
    @patch("core.library.chat")
    def test_analyze_titles_only(self, chat, models):
        keys = [self.lib.save("", name, "私密內文") for name in ["單元2", "單元1"]]
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            page = client.get("/bookmarks").text
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]
            data = {"keys": keys, "preferences": {"model": "demo"}}

            def analyze(order, reason):
                text = json.dumps({"order": order, "reason": reason})
                chat.return_value.json.return_value = {"message": {"content": text}}
                return client.post("/bookmarks/analyze", json=data)

            with patch.object(self.lib, "read", side_effect=AssertionError):
                self.assertEqual(
                    analyze([2, 1], "依單元").json(), {"order": [2, 1], "reason": "依單元"}
                )
                messages = chat.call_args.args[1]["messages"]
                self.assertEqual(json.loads(messages[-1]["content"]), [[1, "單元2"], [2, "單元1"]])
                self.assertNotIn("私密內文", str(messages))
                for order in [[1, 1], [1], [1, 3], [True, 2]]:
                    self.assertEqual(analyze(order, "依單元").status_code, 400)
                self.assertEqual(analyze([1, 2], "").status_code, 400)
            data["keys"].reverse()
            with patch("core.bookmarks.synthesize", return_value="總筆記") as merge:
                self.assertEqual(client.post("/bookmarks/merge", json=data).status_code, 200)
                self.assertEqual([n for n, _ in merge.call_args.args[0]], ["單元1", "單元2"])

    @patch("core.library.chat")
    def test_order_retry_with_fifteen_titles(self, chat):
        titles = [f"單元{i}" for i in range(15, 0, -1)]

        def reply(order):
            response = Mock()
            text = json.dumps({"order": order, "reason": "依單元順序"})
            response.json.return_value = {"message": {"content": text}}
            return response

        expected = list(range(15, 0, -1))
        chat.side_effect = [reply([2, 1]), reply(list(map(str, expected)))]
        result = suggest_order(titles, "", "demo", self.root)
        self.assertEqual(result["order"], expected)
        schema = chat.call_args_list[0].args[1]["format"]["properties"]["order"]
        self.assertEqual(schema["minItems"], 15)
        self.assertEqual(schema["maxItems"], 15)
        self.assertIn("2/15", chat.call_args.args[1]["messages"][0]["content"])
        chat.side_effect = [reply([1, 1])] * 2
        with self.assertRaisesRegex(ValueError, "重複編號"):
            suggest_order(titles, "", "demo", self.root)
        self.assertEqual(chat.call_count, 4)

    @patch("core.bookmarks.list_models", return_value=["demo"])
    @patch("core.bookmarks.synthesize")
    def test_merge_progress_isolated_and_cleaned(self, merge, models):
        keys = [self.lib.save("", title, "內容") for title in ("甲", "乙")]
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            page = client.get("/bookmarks").text
            self.assertNotIn('href="/rd"', page)
            self.assertEqual(client.get("/rd").status_code, 200)
            self.assertEqual(client.post("/bookmarks/progress", json={}).status_code, 403)
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]

            def status(job):
                return client.post("/bookmarks/progress", json={"job": job}).json()["stage"]

            def run(*args, **kwargs):
                args[4](0.95, desc="整合筆記 · 第 1 輪 2/5")
                self.assertIn("2/5", status("one"))
                self.assertIsNone(status("two"))
                if failed:
                    raise ValueError("整合失敗")
                return "完成"

            merge.side_effect = run
            data = {"keys": keys, "preferences": {"model": "demo"}, "job": "one"}
            for failed in (True, False):
                result = client.post("/bookmarks/merge", json=data)
                self.assertEqual(result.status_code, 400 if failed else 200)
                self.assertIsNone(status("one"))

    @patch("core.bookmarks.list_models", return_value=["demo"])
    @patch("core.bookmarks.synthesize", return_value="總筆記\n\n## 分組重點\n完整內容")
    def test_order_dialog_destination_and_retry(self, merge, models):
        keys = [self.lib.save("同分類", title, "原文") for title in ("甲", "乙")]
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            page = client.get("/bookmarks").text
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]
            self.assertIn('$("orderFolder").value = db.root', page)
            data = {
                "keys": keys,
                "preferences": {"model": "demo"},
                "folder": ROOT,
                "title": "總筆記",
            }
            first = client.post("/bookmarks/merge", json=data).json()
            data["folder"] = "同分類"
            with patch.object(self.lib, "save", side_effect=OSError("磁碟已滿")):
                failed = client.post("/bookmarks/merge", json=data).json()
            self.assertNotIn("id", failed)
            self.assertIn("磁碟已滿", failed["save_error"])
            self.assertEqual(failed["body"], merge.return_value)
            retry = {
                "folder": data["folder"],
                "title": data["title"],
                "body": failed["body"],
                "result_id": failed["result_id"],
            }
            for _ in range(2):
                saved = client.post("/bookmarks/retry-merge-save", json=retry).json()
                self.assertEqual(saved["id"], failed["result_id"])
            self.assertEqual(merge.call_count, 2)
        reopened = Library(self.root)
        notes = {n["id"]: n["folder"] for n in reopened.catalog()["notes"]}
        self.assertEqual(len(notes), 4)
        self.assertEqual(notes[first["id"]], ROOT)
        self.assertEqual(notes[saved["id"]], "同分類")
        self.assertEqual(
            reopened.read([first["id"], saved["id"]]), [("總筆記", merge.return_value)] * 2
        )
        self.assertEqual(reopened.read(keys), [("甲", "原文"), ("乙", "原文")])

    def test_companion_page(self):
        key = self.lib.save(None, "原稿", "## 重點\n\n<script>alert(1)</script>")
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            html = client.get("/bookmarks").text
            self.assertIn("我的書籤", html)
            self.assertEqual(client.post("/bookmarks/index", json={}).status_code, 403)
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', html)[1]
            catalog = client.post("/bookmarks/index", json={}).json()
            self.assertEqual(catalog["notes"][0]["folder"], ROOT)
            info = {"keys": [key]}
            rendered = client.post("/bookmarks/read", json=info).json()["html"]
            self.assertIn("<h2>重點</h2>", rendered)
            self.assertNotIn("<script>", rendered)
            self.assertEqual(client.post("/bookmarks/delete", json=info).status_code, 400)
            plan = client.post("/bookmarks/plan", json=info).json()
            self.lib.rename(key, "改名")
            self.assertEqual(
                client.post("/bookmarks/delete", json={**info, "plan": plan}).status_code, 400
            )
            self.assertEqual(len(self.lib.index()[1]), 1)

    def test_add_note_dialog(self):
        session = self.root / "session-test"
        session.mkdir()
        run = session / "run-1.json"
        run.write_text(json.dumps({"title": "課程", "summary": "筆記"}), encoding="utf8")
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            page = client.get("/bookmarks").text
            self.assertIn('id="newNote"', page)
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]
            key = client.post("/bookmarks/runs", json={}).json()[0][1]
            create = "/bookmarks/create"
            self.assertEqual(client.post(create, json={"run": "../bad"}).status_code, 400)
            saved = client.post(create, json={"run": key, "folder": "收藏"}).json()["id"]
            manual = client.post(create, json={"title": "自訂", "body": "## 內容"}).json()["id"]
            run.unlink()
            self.assertEqual(
                self.lib.read([saved, manual]), [("課程", "筆記"), ("自訂", "## 內容")]
            )

    def test_local_math_assets_and_markdown(self):
        body = r"""## 筆記

**公式** $x_1 + y_2$ 和 \(\sqrt{2}\)

$$
\begin{matrix}a & b \\ c & d\end{matrix}
$$

\[\frac{1}{2}\]

| 變數 |
| --- |
| $a_i$ |

程式 __範例__ `$x$` 和 \$50，價格 $10 或 $20。

```tex
\[example\]
```
"""
        key = self.lib.save(None, "數學", body)
        with TestClient(FastAPI(routes=routes(self.lib, {}))) as client:
            page = client.get("/bookmarks").text
            client.headers["X-FFNote"] = re.search(r'<script nonce="([^"]+)"', page)[1]
            for asset in ("katex.min.js", "katex.min.css", "fonts/KaTeX_Main-Regular.woff2"):
                self.assertEqual(client.get("/bookmarks/katex/" + asset).status_code, 200)
            html = client.post("/bookmarks/read", json={"keys": [key]}).json()["html"]
            self.assertIn("<strong>公式</strong>", html)
            self.assertIn("<table>", html)
            self.assertIn("<code>$x$</code>", html)
            self.assertIn(r"\[example\]", html)
            self.assertIn(r"a &amp; b \\ c &amp; d", html)
            self.assertEqual(html.count('data-tex="inline"'), 3)
            self.assertEqual(html.count('data-tex="block"'), 2)
            self.assertEqual(client.post("/bookmarks/md", json={"keys": [key]}).text, body)

    def test_math_escapes_html(self):
        from core.bookmarks import reader

        html = reader("$<script>alert(1)</script>$")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
