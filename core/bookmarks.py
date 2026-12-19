"""Same-origin companion page for the local FFNote application."""

import secrets
from html import escape
from pathlib import Path
from threading import Lock

import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from markdown_it import MarkdownIt
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

from core.backup import export_library, import_library, validate
from core.library import ROOT, suggest_order, synthesize
from core.notes_export import render_pdf
from core.ollama import list_models
from core.prompts import ROLES
from core.runs import note_runs

_DELIMITERS = {"$$": "$$", r"\[": r"\]", r"\(": r"\)", "$": "$"}


def math_rule(state, silent):
    """Consume TeX before Markdown can strip backslashes or parse emphasis."""
    text, pos = state.src, state.pos
    opening = text[pos : pos + 2]
    if opening not in _DELIMITERS:
        opening = text[pos]
    if opening not in _DELIMITERS:
        return False
    start = pos + len(opening)
    if opening == "$" and (start >= state.posMax or text[start].isspace()):
        return False
    closing = _DELIMITERS[opening]
    end = start
    while True:
        end = text.find(closing, end, state.posMax)
        if end < 0:
            return False
        before = end
        while before > start and text[before - 1] == "\\":
            before -= 1
        if (end - before) % 2 == 0:
            break
        end += 1
    content = text[start:end]
    after = end + len(closing)
    if not content.strip() or (
        opening == "$"
        and (content[-1].isspace() or "\n" in content or text[after : after + 1].isdigit())
    ):
        return False
    if not silent:
        token = state.push("math", "", 0)
        token.content = content
        token.markup = opening
    state.pos = after
    return True


def render_math(tokens, idx, options, env):
    token = tokens[idx]
    mode = "block" if token.markup in ("$$", r"\[") else "inline"
    return f'<span data-tex="{mode}">{escape(token.content)}</span>'


def reader(body):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    md.disable("image")
    md.inline.ruler.before("escape", "math", math_rule)
    md.renderer.rules["math"] = render_math
    return md.render(body)


def routes(library, prompts):
    router = APIRouter()
    token = secrets.token_urlsafe()
    merge_lock = Lock()

    active = {}
    progress_lock = Lock()

    @router.get("/rd", include_in_schema=False)
    def experiments():
        return HTMLResponse(
            Path(__file__).with_name("rd.html").read_text(encoding="utf8"),
            headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"},
        )

    @router.get("/bookmarks", include_in_schema=False)
    def page():
        template = Path(__file__).with_name("bookmarks.html").read_text(encoding="utf8")
        return HTMLResponse(
            template.replace(
                "__RD_JS__", Path(__file__).with_name("rd.js").read_text(encoding="utf8")
            )
            .replace(
                "__ROLE_OPTIONS__", "".join(f"<option>{escape(role)}</option>" for role in ROLES)
            )
            .replace(
                "__PROMPT_OPTIONS__",
                "".join(f"<option>{escape(name)}</option>" for name in prompts),
            )
            .replace("__TOKEN__", token)
            .replace(
                "__THEME_JS__", Path(__file__).with_name("theme.js").read_text(encoding="utf8")
            ),
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'none'; script-src 'nonce-"
                + token
                + "'; style-src 'self' 'unsafe-inline'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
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
        job = data.get("job")
        registered = False

        def progress(_fraction, desc):
            if registered:
                with progress_lock:
                    active[job] = desc

        try:
            if action == "progress":
                with progress_lock:
                    return {"stage": active.get(job)}
            if action == "merge" and job:
                if not isinstance(job, str) or len(job) > 80:
                    raise ValueError("彙整識別碼錯誤")
                with progress_lock:
                    if job in active:
                        raise ValueError("彙整工作已在執行")
                    active[job] = "檢查 Ollama 模型"
                    registered = True
            if action == "export":
                return export_library(library)
            if action == "check-import":
                validate(data)
                return {"folders": len(data["folders"]), "notes": len(data["notes"])}
            if action == "import":
                return import_library(library, data)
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
            elif action == "retry-merge-save":
                result_id = data["result_id"]
                if not isinstance(result_id, str) or len(result_id) != 32:
                    raise ValueError("無效的總筆記識別碼")
                return {"id": library.save(folder, title, data["body"], result_id=result_id)}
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
            elif action in ("merge", "analyze"):
                if len(set(keys)) < 2:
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
                progress(0, "等待彙整佇列")
                with merge_lock:
                    if action == "analyze":
                        titles = {n["id"]: n["title"] for n in library.catalog()["notes"]}
                        if len(keys) != len(set(keys)) or any(k not in titles for k in keys):
                            raise ValueError("筆記清單已變動，請重新整理。")
                        return suggest_order(
                            [titles[k] for k in keys],
                            address,
                            model,
                            library.path.parent,
                            prefs.get("thread_limit", 0),
                            prefs.get("cpu_only", False),
                        )
                    progress(0, "讀取所選筆記")
                    items = library.read(keys)
                    role = (
                        prefs.get("custom_role", "").strip()
                        if prefs.get("mode") == "進階版"
                        else prefs.get("preset_role", "通用")
                    )
                    if role and role != "通用":
                        if len(role) > 60 or len(role.splitlines()) > 1:
                            raise ValueError("角色請使用 60 字以內的單行名稱。")
                        prompt = f"以{role}的角度整理。\n" + prompt
                    prompt = "按資料編號順序整理，保留前後概念的連貫性和先備知識。\n" + prompt
                    body = synthesize(
                        items,
                        title,
                        address,
                        model,
                        progress,
                        root=library.path.parent,
                        prompt=prompt,
                        threads=prefs.get("thread_limit", 0),
                        cpu_only=prefs.get("cpu_only", False),
                    )
                progress(1, "排版總筆記")
                result = {"body": body, "html": reader(body)}
                # Older pages without a confirmed destination still save manually.
                if "folder" in data:
                    progress(1, "儲存總筆記")
                    result_id = secrets.token_hex(16)
                    try:
                        result["id"] = library.save(folder, title, body, result_id=result_id)
                    except Exception as exc:  # noqa: BLE001 - preserve the generated preview
                        result.update(result_id=result_id, save_error=str(exc))
                return result
            else:
                raise HTTPException(404)
            return library.catalog()
        except (ValueError, KeyError, TypeError, IndexError, requests.RequestException) as exc:
            raise HTTPException(400, str(exc)) from exc

        finally:
            if registered:
                with progress_lock:
                    active.pop(job, None)

    assets = Path(__file__).parent / "vendor" / "katex"
    return [*router.routes, Mount("/bookmarks/katex", app=StaticFiles(directory=assets))]
