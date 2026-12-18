"""Same-origin companion page for the local FFNote application."""

import secrets
from pathlib import Path
from threading import Lock

import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from markdown_it import MarkdownIt

from core.library import ROOT, synthesize
from core.notes_export import render_pdf
from core.ollama import list_models
from core.runs import note_runs


def reader(body):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    md.disable("image")
    return md.render(body)


def routes(library, prompts):
    router = APIRouter()
    token = secrets.token_urlsafe()
    merge_lock = Lock()

    @router.get("/bookmarks", include_in_schema=False)
    def page():
        template = Path(__file__).with_name("bookmarks.html").read_text(encoding="utf8")
        return HTMLResponse(
            template.replace("__TOKEN__", token),
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'none'; script-src 'nonce-"
                + token
                + "'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            },
        )

    @router.post("/bookmarks/{action}", include_in_schema=False)
    def operate(action: str, request: Request, data: dict):
        if (
            request.headers.get("x-ffnote") != token
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
        ):
            raise HTTPException(403, "請重新開啟書籤。")
        keys = data.get("keys", [])
        folder = data.get("folder", ROOT)
        title = data.get("title", "")
        try:
            if action == "index":
                return library.catalog()
            if action == "runs":
                return note_runs(library.path.parent)
            if action == "create":
                if data.get("run"):
                    name, body = note_runs(library.path.parent, [data["run"]])[0]
                    title = title.strip() or name
                else:
                    body = data["body"]
                return {"id": library.save(folder, title, body)}
            if action == "folder":
                library.change_folder(folder, data.get("parent", ROOT), data.get("previous"))
            elif action == "rename":
                library.rename(keys[0], title)
            elif action == "move":
                library.move(keys, folder)
            elif action == "copy":
                for name, body in library.read(keys):
                    library.save(folder, name, body)
            elif action == "save":
                library.save(folder, title, data["body"])
            elif action in ("plan", "delete"):
                expected = data.get("plan")
                if action == "delete" and not expected:
                    raise ValueError("請先確認刪除清單。")
                if data.get("whole"):
                    plan = library.folder_plan(folder, expected if action == "delete" else None)
                else:
                    _, rows = library.deletion(keys)
                    plan = {"notes": [list(r) for r in rows], "folders": []}
                    if action == "delete":
                        if expected != plan:
                            raise ValueError("筆記已變更，請重新確認。")
                        library.delete((None, rows))
                if action == "plan":
                    return plan
            elif action in ("read", "pdf", "md"):
                body = library.read(keys)[0][1] if keys else data["body"]
                if action == "read":
                    return {"html": reader(body)}
                return Response(
                    render_pdf(body) if action == "pdf" else body.encode(),
                    media_type="application/pdf" if action == "pdf" else "text/markdown",
                )
            elif action == "merge":
                items = library.read(keys)
                if len(items) < 2:
                    raise ValueError("請至少選兩份筆記。")
                prefs = data["preferences"]
                address = prefs.get("address", "")
                model = prefs.get("model")
                if not model or model not in list_models(address):
                    raise ValueError("請在主頁檢查並選擇 Ollama 模型。")
                prompt = (
                    prefs.get("custom_prompt", "")
                    if prefs.get("mode") == "進階版"
                    else prompts.get(prefs.get("preset_prompt"), "")
                )
                with merge_lock:
                    body = synthesize(
                        items,
                        title,
                        address,
                        model,
                        lambda *a, **k: None,
                        root=library.path.parent,
                        prompt=prompt,
                        threads=prefs.get("thread_limit", 0),
                        cpu_only=prefs.get("cpu_only", False),
                    )
                return {"body": body, "html": reader(body)}
            else:
                raise HTTPException(404)
            return library.catalog()
        except (ValueError, KeyError, TypeError, IndexError, requests.RequestException) as exc:
            raise HTTPException(400, str(exc)) from exc

    return router.routes
