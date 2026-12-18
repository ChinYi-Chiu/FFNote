"""Portable bookmarks only. Validate the complete archive before merging it."""

import json
from collections import defaultdict, deque
from uuid import NAMESPACE_URL, uuid5

from core.library import ROOT, folder_name

FORMAT = "FFNote.bookmarks"


def export_library(library):
    with library.connect() as db:
        db.execute("BEGIN")
        folders = library.tree(db)
        rows = db.execute("SELECT id,folder,title,body,created FROM notes ORDER BY rowid")
        notes = [
            dict(zip(("id", "folder", "title", "body", "created"), row, strict=True))
            for row in rows
        ]
    return {"format": FORMAT, "version": 1, "folders": folders, "notes": notes}


def validate(data):
    if (
        not isinstance(data, dict)
        or data.get("format") != FORMAT
        or data.get("version") != 1
        or type(data["version"]) is not int
        or not isinstance(data.get("folders"), dict)
        or not isinstance(data.get("notes"), list)
    ):
        raise ValueError("請選擇 FFNote 書籤備份（第 1 版 JSON）。")
    tree = data["folders"]
    children = defaultdict(list)
    for name, parent in tree.items():
        if (
            not isinstance(parent, str)
            or name == ROOT
            or folder_name(name) != name
            or (parent != ROOT and parent not in tree)
        ):
            raise ValueError("備份中的資料夾名稱或上層位置無效。")
        children[parent].append(name)
    order = []
    queue = deque([ROOT])
    while queue:
        parent = queue.popleft()
        queue.extend(children[parent])
        order.extend(children[parent])
    if len(order) != len(tree):
        raise ValueError("資料夾結構含有循環。")
    seen = set()
    for row in data["notes"]:
        if (
            not isinstance(row, dict)
            or not all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("id", "title", "body", "folder")
            )
            or not (row.get("created") is None or isinstance(row["created"], str))
            or row["id"] in seen
            or (row["folder"] != ROOT and row["folder"] not in tree)
        ):
            raise ValueError("備份中的筆記格式、編號或位置無效。")
        seen.add(row["id"])
    return order


def import_library(library, data):
    order = validate(data)
    added = folders = 0
    with library.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        existing = library.tree(db)
        mapping = {ROOT: ROOT}
        for name in order:
            parent = mapping[data["folders"][name]]
            target = name
            suffix = 1
            while target in existing and existing[target] != parent:
                target = f"{name}（匯入 {suffix}）"
                suffix += 1
            if target not in existing:
                db.execute("INSERT INTO folders VALUES(?,?)", (target, parent))
                existing[target] = parent
                folders += 1
            mapping[name] = target

        for note in data["notes"]:
            key = note["id"]
            values = (mapping[note["folder"]], note["title"], note["body"], note.get("created"))
            # A stable alternative ID keeps repeated imports idempotent after a local edit.
            while True:
                row = db.execute(
                    "SELECT folder,title,body,created FROM notes WHERE id=?", (key,)
                ).fetchone()
                if row is None:
                    db.execute(
                        "INSERT INTO notes(id,folder,title,body,created) VALUES(?,?,?,?,?)",
                        (key, *values),
                    )
                    added += 1
                    break
                if row == values:
                    break
                key = uuid5(NAMESPACE_URL, json.dumps([key, *values])).hex
    return {"added": added, "folders": folders, "skipped": len(data["notes"]) - added}
