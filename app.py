import json
from base64 import b64encode
from dataclasses import replace
from functools import partial
from pathlib import Path
from uuid import uuid4

import gradio as gr

from core.bookmarks import routes
from core.corrector import get_ollama_models
from core.guard import MODES, Budget
from core.guard import inspect as inspect_resources
from core.library import ROOT, Library, synthesize
from core.notes_export import SCOPES, render_pdf, select_notes
from core.ollama import list_models, normalize_endpoint
from core.pipeline import OFFLINE, SCRIPTS, STAGES, Pipeline, Settings
from core.remote_whisper import check_server
from core.resilience import Control, export_csv
from core.runs import available, note_runs, restore, restore_visible
from core.series import playlist, retry_merge, run_series
from core.speakers import names
from core.timing import display

ROLES = ["通用", "電子工程師", "音樂家", "醫學講師", "軟體工程師"]
PROMPTS = {
    "技術筆記": "",
    "會議紀錄": "整理議題、決議、待辦、負責人和期限，未提及者請勿推測。",
    "課程複習": "整理學習目標、概念、例子和複習問題。",
    "快速導讀": "用五個短句列出最值得記住的內容。",
}
LANGUAGES = ["英文", "日文", "韓文", "法文", "德文", "西班牙文", "繁體中文", "簡體中文"]
TRACKS = {
    "raw": "原始逐字稿",
    "corrected": "校正後逐字稿",
    "translated": "翻譯後逐字稿",
}


def process_pipeline(
    url_or_file,
    topic,
    whisper_model_name,
    ollama_model_name,
    progress=gr.Progress(),  # noqa: B008
):
    """Keep the original four-output API for existing clients."""
    pipeline = Pipeline()
    pipeline.run(
        url_or_file,
        whisper_model_name,
        Settings(topic, ollama_model_name),
        progress,
        gr.Warning,
    )
    return (
        pipeline.text("raw"),
        pipeline.text("corrected"),
        pipeline.diff,
        pipeline.summary,
    )


def refresh_model(address, current):
    try:
        endpoint = normalize_endpoint(address)
        choices = list_models(endpoint)
    except ValueError as exc:
        return gr.update(choices=[], value=None), f"檢查失敗：{exc}", address.strip()
    value = next(
        (m for m in choices if m.casefold() == (current or "").casefold()),
        next(iter(choices), None),
    )
    status = (
        f"已連線至 {endpoint}，找到 {len(choices)} 個模型。"
        if choices
        else (f"已連線至 {endpoint}，尚未安裝模型。")
    )
    return gr.update(choices=choices, value=value), status, address.strip()


def address_changed(address):
    if not address.strip():
        return refresh_model("", None)
    return gr.update(choices=[], value=None), "位址已變更，請按「檢查模型」。", None


def checked_endpoint(address, checked):
    if address.strip() and address.strip() != checked:
        raise gr.Error("請先按「檢查模型」確認新位址。")
    try:
        return normalize_endpoint(address)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def preflight(model, address, checked, stage):
    endpoint = checked_endpoint(address, checked)
    if model in get_ollama_models(endpoint):
        return ""
    if stage not in ("auto", "full", "whisper"):
        raise gr.Error("請檢查 Ollama 模型。原稿已保留，不會重新下載或轉錄。")
    return OFFLINE


def save(pipeline, name, text):
    if not pipeline or name not in pipeline.active:
        return
    changed = pipeline.active[name].edit(text)
    if changed and name == "corrected":
        pipeline.dirty = True


def autosave(name, pipeline, text):
    try:
        save(pipeline, name, text)
    except ValueError as exc:
        return str(exc)
    return "已暫存" if pipeline and name in pipeline.active else ""


def make_settings(
    stage,
    whisper_address,
    topic,
    whisper,
    model,
    address,
    checked,
    script,
    correct,
    summarize,
    mode,
    preset_role,
    custom_role,
    preset_prompt,
    custom_prompt,
    translate,
    target,
    detect,
    speaker_names,
    thread_limit,
    cpu_only,
    resource_mode,
    cap,
    reserve,
    ram_floor,
    shared,
):
    advanced = mode == "進階版"
    role = custom_role.strip() if advanced else preset_role
    if advanced and (len(role) > 60 or len(role.splitlines()) > 1):
        raise gr.Error("校正角色請使用 60 字以內的單行領域名稱。")
    if stage == "correct_only":
        translate = False
        summarize = False
    if stage in ("summary", "integrate"):
        translate = False
        summarize = True
    if stage == "translation":
        translate = True
    if translate and not (target or "").strip():
        raise gr.Error("請填寫翻譯語言。")
    prompt = custom_prompt.strip() if advanced else PROMPTS[preset_prompt]
    try:
        speakers = names(speaker_names) if detect else ()
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return Settings(
        topic,
        model,
        script,
        correct,
        summarize,
        role,
        prompt,
        target if translate else "",
        address=checked_endpoint(address, checked),
        whisper_address=whisper_address.strip(),
        speakers=speakers,
        threads=int(thread_limit),
        cpu_only=cpu_only,
        budget=Budget(resource_mode, cap, reserve, ram_floor, shared),
    )


def start(
    pipeline,
    stage,
    whisper_address,
    token,
    source,
    topic,
    whisper,
    model,
    address,
    checked,
    script,
    correct,
    summarize,
    mode,
    preset_role,
    custom_role,
    preset_prompt,
    custom_prompt,
    translate,
    target,
    detect,
    speaker_names,
    thread_limit,
    cpu_only,
    resource_mode,
    cap,
    reserve,
    ram_floor,
    shared,
    raw,
    corrected,
    translated,
    progress=gr.Progress(),  # noqa: B008
):
    pipeline = pipeline or Pipeline()
    try:
        stage = restore_visible(pipeline, raw, corrected, translated, source, whisper, stage)
    except ValueError as exc:
        raise gr.Error(f"無法還原畫面原稿：{exc}") from exc
    settings = make_settings(
        stage,
        whisper_address,
        topic,
        whisper,
        model,
        address,
        checked,
        script,
        correct,
        summarize,
        mode,
        preset_role,
        custom_role,
        preset_prompt,
        custom_prompt,
        translate,
        target,
        detect,
        speaker_names,
        thread_limit,
        cpu_only,
        resource_mode,
        cap,
        reserve,
        ram_floor,
        shared,
    )
    try:
        for name, text in zip(TRACKS, (raw, corrected, translated)):
            save(pipeline, name, text)
        pipeline.run(source, whisper, settings, progress, gr.Warning, stage, token)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (
        pipeline,
        *(pipeline.text(name) for name in TRACKS),
        pipeline.diff,
        pipeline.summary,
        None,
        f"執行完成 · {STAGES[stage]}",
        refresh_runs(),
        stage,
        display(pipeline.timing),
    )


def update_notes(
    pipeline,
    corrected,
    translated,
    address,
    whisper_address,
    token,
    thread_limit,
    cpu_only,
    resource_mode,
    cap,
    reserve,
    ram_floor,
    shared,
    progress=gr.Progress(),  # noqa: B008
):
    try:
        save(pipeline, "corrected", corrected)
        if not pipeline or not pipeline.dirty:
            return gr.skip(), gr.skip(), gr.skip()
        save(pipeline, "translated", translated)
        if normalize_endpoint(address) != pipeline.settings.address:
            gr.Warning("已暫存修改。Ollama 位址已變更，請檢查模型並按開始以更新筆記與翻譯。")
            return gr.skip(), gr.skip(), gr.skip()
        pipeline.settings = replace(
            pipeline.settings,
            threads=int(thread_limit),
            cpu_only=cpu_only,
            whisper_address=whisper_address.strip(),
            budget=Budget(resource_mode, cap, reserve, ram_floor, shared),
        )
        pipeline.downstream(progress, gr.Warning, token=token)
        return pipeline.summary, pipeline.text("translated"), display(pipeline.timing)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def history(name, action, pipeline, text):
    if not pipeline or name not in pipeline.active:
        return gr.skip()
    track = pipeline.active[name]
    try:
        save(pipeline, name, text)
    except ValueError:
        # Undo also lets users recover from a malformed timestamp.
        return track.read()
    if track.edit(track.read(), action) and name == "corrected":
        pipeline.dirty = True
    return track.read()


def export(name, pipeline, text):
    if not pipeline or name not in pipeline.active:
        raise gr.Error("請先生成此版本的逐字稿。")
    try:
        save(pipeline, name, text)
        return pipeline.active[name].export()
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def refresh_runs():
    choices = available()
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


def load_run(selection, upload, address, current):
    pipeline = Pipeline()
    try:
        data = restore(pipeline, selection, upload)
        pipeline.settings = Settings(
            topic=data.get("topic", ""),
            model=current,
            script=data.get("script", "繁體中文"),
            address=normalize_endpoint(address),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise gr.Error(f"無法載入：{exc}") from exc
    return (
        pipeline,
        pipeline.source,
        pipeline.settings.topic,
        pipeline.whisper_name,
        pipeline.settings.script,
        "downstream" if SCRIPTS[pipeline.settings.script] else "correct_only",
        *(pipeline.text(name) for name in TRACKS),
        pipeline.diff,
        pipeline.summary,
        None,
        "已載入原稿，請確認執行起點與 Ollama 模型。",
        display(pipeline.timing),
    )


def export_notes(extension, markdown, scope):
    try:
        text = select_notes(markdown, scope)
        content = render_pdf(text) if extension == "pdf" else text.encode("utf-8")
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return [f"FFNote-{SCOPES[scope]}.{extension}", b64encode(content).decode("ascii")]


DOWNLOAD_NOTES = """
([name, content]) => {
    const bytes = Uint8Array.from(atob(content), c => c.charCodeAt(0));
    const type = name.endsWith(".pdf") ? "application/pdf" : "text/markdown;charset=utf-8";
    const url = URL.createObjectURL(new Blob([bytes], {type}));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
}
"""


def editor(name, label):
    with gr.Tab(label):
        box = gr.Textbox(
            label=label,
            lines=15,
            interactive=True,
            info="保留每行時間標記，只編輯文字。"
            + {
                "raw": "再次按開始才會套用修改。",
                "corrected": "離開編輯框後自動更新筆記與翻譯。",
                "translated": "匯出時使用最新文字。",
            }[name],
        )
        with gr.Row():
            undo = gr.Button("復原 Undo")
            redo = gr.Button("重做 Redo")
            download = gr.Button("匯出全片 SRT")
        return box, undo, redo, download


LOAD_PREFERENCES = """
() => {
    try { return [localStorage.getItem("ffnote.preferences.v1") || "{}"]; }
    catch { return ["{}"]; }
}
"""

SAVE_PREFERENCE = """
(value) => {
    const key = "FIELD_NAME";
    if (value == null) return;
    try {
        const saved = JSON.parse(localStorage.getItem("ffnote.preferences.v1") || "{}");
        if (key === "address" || key === "whisper_address") {
            if (/[@?#]/.test(value)) value = "";
        }
        saved[key] = value;
        localStorage.setItem("ffnote.preferences.v1", JSON.stringify(saved));
    } catch { console.warn("無法保存 FFNote 偏好"); }
}
"""


def restore_preferences(raw):
    try:
        data = json.loads(raw or "{}")
    except (ValueError, TypeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    values = {}
    for key, field in preferences.items():
        default = field.value
        value = data.get(key, default)
        if key == "model":
            values[key] = value if isinstance(value, str) else None
        elif key in ("cap", "reserve", "ram_floor"):
            values[key] = (
                value if type(value) is int and field.minimum <= value <= field.maximum else default
            )
        elif key == "resource_mode":
            values[key] = value if value in MODES else default
        elif key == "thread_limit":
            values[key] = value if type(value) is int and 0 <= value <= 16 else 0
        elif isinstance(default, bool):
            values[key] = value if isinstance(value, bool) else default
        elif isinstance(value, str) and (
            key not in ("whisper", "script", "mode", "preset_role", "preset_prompt")
            or value in [option[1] for option in field.choices]
        ):
            values[key] = value
        else:
            values[key] = default
    address = values["address"].strip()
    current = values["model"]
    if address:
        values["model"] = gr.update(choices=[current] if current else [], value=current)
        status = "已還原上次位址，請按「檢查模型」確認連線。"
        checked = None
    else:
        values["model"], status, checked = refresh_model("", current)
    advanced = values["mode"] == "進階版"
    return (
        *values.values(),
        status,
        checked,
        gr.update(visible=not advanced),
        gr.update(visible=advanced),
    )


library = Library()


def refresh_library():
    folders, choices = library.index()
    return (
        gr.update(choices=note_runs(), value=[]),
        gr.update(choices=choices, value=[]),
        *(gr.update(choices=folders) for _ in range(2)),
    )


def save_bookmark(folder, title, body, pipeline=None):
    title = (
        title.strip()
        or (pipeline.media_title or pipeline.settings.topic or pipeline.source if pipeline else "")
        or "未命名筆記"
    )
    try:
        library.save(folder, title, body)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return "已收藏，可從右上角「書籤」查看。"


def prepare_merge(selected_runs, keys, title):
    title = title.strip()
    if not title:
        raise gr.Error("請填寫彙整標題。")
    try:
        runs = note_runs(selected=selected_runs or [])
        books = library.read(keys) if keys else []
        catalog = library.catalog()
    except Exception as exc:
        raise gr.Error(f"無法讀取來源，請更新清單 · {exc}") from exc
    items = runs + books
    if len(items) < 2:
        raise gr.Error("請至少勾選兩份筆記。")
    folders = [ROOT, *sorted(catalog["folders"])]
    locations = {row["id"]: row["folder"] for row in catalog["notes"]}
    origins = ["歷史 Run"] * len(runs) + [locations.get(k, ROOT) for k in dict.fromkeys(keys or [])]
    default = origins[0] if not runs and len(set(origins)) == 1 and origins[0] in folders else ROOT
    lines = [
        f"{i}. 【{origin}】{' '.join(name.splitlines())}"
        for i, (origin, (name, _)) in enumerate(zip(origins, items, strict=True), 1)
    ]
    return (
        (title, items, folders),
        gr.update(visible=False),
        gr.update(visible=True),
        f"《{title}》\n" + "\n".join(lines),
        gr.update(choices=folders, value=default),
    )


def cancel_merge():
    return None, gr.update(visible=True), gr.update(visible=False)


def store_merge(result):
    if not result:
        return gr.skip(), gr.skip(), gr.skip()
    key, folder, title, body = result
    try:
        library.save(folder, title, body, result_id=key)
    except Exception as exc:  # noqa: BLE001 - preserve generated output even on storage failure
        message = f"彙整完成，但儲存失敗（{folder}）· {exc}。可下載或重試儲存。"
        gr.Warning(message)
        return result, message, gr.update(visible=True)
    return None, f"已儲存至：{folder}", gr.update(visible=False)


def merge_bookmarks(
    plan,
    folder,
    address,
    checked,
    model,
    mode,
    preset,
    custom,
    whisper_address,
    token,
    thread_limit,
    cpu_only,
    resource_mode,
    cap,
    reserve,
    ram_floor,
    shared,
    progress=gr.Progress(),  # noqa: B008
):
    if not plan or folder not in plan[2]:
        raise gr.Error("請重新確認來源與儲存位置。")
    title, items, _ = plan
    endpoint = checked_endpoint(address, checked)
    try:
        body = synthesize(
            items,
            title,
            endpoint,
            model,
            progress,
            prompt=custom if mode == "進階版" else PROMPTS[preset],
            threads=thread_limit,
            whisper=whisper_address,
            token=token,
            cpu_only=cpu_only,
            budget=Budget(resource_mode, cap, reserve, ram_floor, shared),
        )
    except Exception as exc:
        raise gr.Error(f"彙整失敗 · {exc}") from exc
    return (*cancel_merge(), body, *store_merge((uuid4().hex, folder, title, body)))


def batch(
    control,
    preload,
    lines,
    collect,
    folder,
    combine,
    title,
    whisper_address,
    token,
    topic,
    whisper,
    model,
    address,
    checked,
    script,
    correct,
    summarize,
    mode,
    preset_role,
    custom_role,
    preset_prompt,
    custom_prompt,
    translate,
    target,
    detect,
    speaker_names,
    thread_limit,
    cpu_only,
    resource_mode,
    cap,
    reserve,
    ram_floor,
    shared,
    progress=gr.Progress(),  # noqa: B008
):
    settings = make_settings(
        "auto",
        whisper_address,
        topic,
        whisper,
        model,
        address,
        checked,
        script,
        correct,
        summarize,
        mode,
        preset_role,
        custom_role,
        preset_prompt,
        custom_prompt,
        translate,
        target,
        detect,
        speaker_names,
        thread_limit,
        cpu_only,
        resource_mode,
        cap,
        reserve,
        ram_floor,
        shared,
    )
    try:
        control.pending = None
        control.paths.clear()
        control.ready.set()
        control.notice = gr.Warning
        control.prefetch = preload
        yield from control.drive(
            run_series(
                lines,
                whisper,
                token,
                settings,
                ((folder or "").strip() or ROOT) if collect else "",
                combine,
                title,
                library,
                progress,
            )
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def retry_batch_notes(control, whisper_address, token, progress=gr.Progress()):  # noqa: B008
    try:
        if control.pending and control.pending[2].whisper_address != whisper_address.strip():
            raise ValueError("請還原本批 Whisper 位址再重試。")
        yield from retry_merge(control, library, progress, token)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def batch_options(enabled):
    return [
        gr.update(interactive=enabled, **({} if enabled else {"value": False})) for _ in range(2)
    ]


def expand_list(url):
    try:
        return playlist(url)
    except Exception as exc:
        raise gr.Error(f"無法讀取播放清單 · {exc}") from exc


def download_buttons(body):
    with gr.Row():
        for label, ext in [("下載 PDF", "pdf"), ("下載 Markdown（MD）", "md")]:
            data = gr.JSON(visible=False)
            gr.Button(label).click(
                partial(export_notes, ext, scope="整份輸出"), body, data
            ).success(None, data, None, js=DOWNLOAD_NOTES)


# Serialize file edits and node changes, including events from different controls.
QUEUE = {"concurrency_id": "pipeline", "concurrency_limit": 1}


class FFBlocks(gr.Blocks):
    def launch(self, *args, **kwargs):
        options = dict(kwargs.pop("app_kwargs", None) or {})
        options["routes"] = [*options.get("routes", []), *routes(library, PROMPTS)]
        return super().launch(*args, app_kwargs=options, **kwargs)


with FFBlocks(title="FFNote") as demo:
    session = gr.State(None)
    warning = gr.Textbox(visible=False)
    with gr.Row():
        gr.Markdown("# 🎙️ FFNote · 語音轉錄與筆記")
        gr.HTML("""<select id="ffnote-theme" aria-label="顯示主題"
          style="padding:8px;background:var(--block-background-fill);color:var(--body-text-color);border:1px solid var(--border-color-primary);border-radius:8px">
          <option value="system">跟隨系統</option><option value="light">淺色主題</option>
          <option value="dark">深色主題</option></select>""")
        open_library = gr.Button("書籤 ↗", scale=0, min_width=120, variant="primary")
        open_library.click(
            None,
            None,
            None,
            js="""() => {window.open('/bookmarks','_blank','popup,width=1360,height=860,noopener');}""",
            queue=False,
        )
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Accordion("Runs · 歷史紀錄與匯入", open=False):
                runs = gr.Dropdown([], label="歷史紀錄", interactive=True, allow_custom_value=True)
                with gr.Row():
                    reload_runs = gr.Button("更新紀錄")
                    load = gr.Button("Load Run · 載入紀錄")
                upload = gr.File(
                    label="匯入原稿（帶時間的 TXT 或 SRT）",
                    file_types=[".txt", ".srt"],
                    type="filepath",
                )
                import_button = gr.Button("匯入逐字稿")
            source = gr.Textbox(label="YouTube 網址或本機音訊路徑")
            topic = gr.Textbox(label="影片主題 / 領域知識")
            with gr.Row():
                whisper = gr.Dropdown(
                    ["large-v3-turbo", "large-v3", "medium", "small"],
                    value="large-v3-turbo",
                    label="Whisper 模型",
                )
                script = gr.Radio(
                    list(SCRIPTS),
                    value="繁體中文",
                    label="逐字稿語言",
                    info="英文與日文指定原音辨識，翻譯請另勾選。中文同音校正僅適用於繁簡中文。",
                )
            with gr.Accordion("Whisper 伺服器（留空使用本機）", open=False):
                whisper_address = gr.Textbox(
                    label="Whisper API 位址",
                    value="",
                    placeholder="http://192.168.18.41:8000",
                    info="填寫後會將音訊傳到這台伺服器，請確認位址可信。",
                )
                token = gr.Textbox(type="password", label="Whisper Token（選填）", value="")
                check_whisper = gr.Button("檢查 Whisper 伺服器")
                whisper_status = gr.Textbox(label="Whisper 狀態", interactive=False)
                check_whisper.click(check_server, [whisper_address, token], whisper_status)
            checked = gr.State("")
            address = gr.Textbox(
                label="Ollama API 位址",
                value="",
                placeholder="http://192.168.1.10:11434",
                info="留空使用本機。指定伺服器後，啟用的 LLM 功能會將文字傳送至該位址。",
            )
            refresh = gr.Button("檢查模型")
            connection = gr.Textbox(label="Ollama 連線狀態", interactive=False)
            model = gr.Dropdown(
                [],
                value=None,
                label="Ollama 模型",
                interactive=True,
                allow_custom_value=True,
            )
            with gr.Row():
                correct = gr.Checkbox(True, label="校正 Corrector")
                summarize = gr.Checkbox(True, label="總結 Summarizer")
                translate = gr.Checkbox(False, label="翻譯")
            target = gr.Dropdown(LANGUAGES, value="英文", label="翻譯語言", allow_custom_value=True)
            with gr.Accordion("提示詞設定", open=False):
                mode = gr.Radio(["簡易版", "進階版"], value="簡易版", label="設定方式")
                with gr.Group() as simple:
                    preset_role = gr.Dropdown(ROLES, value=ROLES[0], label="校正角色範本")
                    preset_prompt = gr.Dropdown(list(PROMPTS), value="技術筆記", label="總結範本")
                with gr.Group(visible=False) as advanced:
                    custom_role = gr.Textbox(label="校正角色 / 領域背景", max_lines=1)
                    custom_prompt = gr.Textbox(
                        label="總結需求",
                        lines=4,
                        placeholder="例如：依照發言順序整理會議決議",
                    )
                mode.change(
                    lambda m: (
                        gr.update(visible=m == "簡易版"),
                        gr.update(visible=m == "進階版"),
                    ),
                    mode,
                    [simple, advanced],
                )
            with gr.Accordion("講者辨識（實驗）", open=False):
                detect = gr.Checkbox(False, label="依聲音分組")
                speaker_names = gr.Textbox(
                    value="講者一,講者二",
                    label="依首次發言順序填入 2–6 個名稱，以逗號分隔",
                    info="每部影片獨立分組。可能認錯，請核對原稿中的【名稱】。",
                )
            with gr.Accordion("資源限制（實驗）", open=False):
                resource_mode = gr.Radio(
                    MODES,
                    value=MODES[0],
                    label="資源管理",
                    info="背景模式降低推論批量、縮短上下文並停用預下載。沿用舊版會略過新增的用量檢查。",
                )
                cap = gr.Slider(
                    0,
                    49152,
                    value=0,
                    step=256,
                    label="單一模型顯存預算（MiB，0 自動）",
                    info="估算值，無法強制限制驅動程式配置。",
                )
                reserve = gr.Slider(0, 16384, value=1536, step=256, label="保留顯存（MiB）")
                ram_floor = gr.Slider(
                    512,
                    32768,
                    value=1536,
                    step=256,
                    label="保留系統 RAM（MiB）",
                    info="留給其他程式使用，數字越大，FFNote 可用的越少。預設 1536，載入本機 Whisper 前另需至少 512 MiB。",
                )
                shared = gr.Checkbox(
                    False,
                    label="遠端 Whisper 與 Ollama 共用同一台主機及 GPU",
                    info="勾選後依新版 Whisper 服務的資源資訊評估遠端 Ollama。未勾選時上述預算僅用於本機。",
                )
                resource_inputs = [resource_mode, cap, reserve, ram_floor, shared]
                probe = gr.Button("檢查可用資源")
                resources_text = gr.Textbox(label="資源快照", interactive=False)
                probe.click(
                    inspect_resources,
                    [whisper_address, token, ram_floor, resource_mode],
                    resources_text,
                    queue=False,
                )
                thread_limit = gr.Slider(
                    0,
                    16,
                    value=0,
                    step=1,
                    label="本機 CPU 工作執行緒上限（每個工具）",
                    info="0 沿用原設定。邊工作邊轉錄建議先試 2。適用本機 Whisper、FFmpeg 和本機 Ollama。",
                )
                cpu_only = gr.Checkbox(
                    False,
                    label="本機 Whisper、Ollama 改用 CPU，讓出 GPU",
                    info="速度可能變慢並增加 RAM 使用量。遠端服務不受影響。",
                )
            stage = gr.Dropdown(
                [(label, key) for key, label in STAGES.items()],
                value="auto",
                label="執行起點",
                info="從校正或後續步驟開始時使用畫面上的稿件，忽略影片欄位。只重做整合筆記會保留現有分段，只更新全片摘要。",
            )
            submit = gr.Button("依選定起點執行", variant="primary")
            gr.Markdown("進度條表示流程位置。實際處理量與已用時間請看進度文字。")
        with gr.Column(scale=3):
            with gr.Tabs():
                editors = {name: editor(name, label) for name, label in TRACKS.items()}
                with gr.Tab("執行計時"):
                    timings = gr.Textbox(
                        label="步驟、狀態、耗時與起訖時間", lines=16, interactive=False
                    )
                    export_one = gr.Button("匯出本次效能 CSV")
                    one_csv = gr.File(label="單片效能紀錄", interactive=False)
                    export_one.click(
                        lambda p: export_csv([getattr(p, "timing", None)]), session, one_csv
                    )
                with gr.Tab("修正紀錄"):
                    diff = gr.Textbox(label="差異", lines=12, interactive=False)
                with gr.Tab("全片重點筆記"):
                    scope = gr.Radio(list(SCOPES), value="整份輸出", label="筆記輸出範圍")
                    with gr.Row():
                        pdf_button = gr.Button("下載 PDF", variant="primary")
                        md_button = gr.Button("下載 Markdown（MD）")
                    with gr.Row():
                        folder = gr.Dropdown(
                            [ROOT],
                            value=ROOT,
                            label="收藏位置（可輸入新名稱）",
                            allow_custom_value=True,
                            interactive=True,
                        )
                        bookmark_title = gr.Textbox(
                            label="書籤標題", placeholder="留空沿用影片名稱"
                        )
                        add = gr.Button("收藏目前的全片筆記")
                    saved_note = gr.Markdown()
                    summary = gr.Markdown()
                    for button, ext in ((pdf_button, "pdf"), (md_button, "md")):
                        download_data = gr.JSON(visible=False)
                        button.click(
                            partial(export_notes, ext), [summary, scope], download_data
                        ).success(None, download_data, None, js=DOWNLOAD_NOTES)
                with gr.Tab("系列批次") as series_tab:
                    with gr.Accordion("從歷史 Run 和書籤製作總筆記", open=False):
                        merge_plan = gr.State(None)
                        unsaved_merge = gr.State(None)
                        with gr.Column() as choose_sources:
                            gr.Markdown(
                                "可跨清單選取至少兩份筆記，沿用左側模型與提示詞，不會重新聽寫。"
                            )
                            selected_runs = gr.Dropdown(
                                [],
                                multiselect=True,
                                interactive=True,
                                label="歷史 Run（只列出有筆記的紀錄）",
                            )
                            picks = gr.Dropdown(
                                [], multiselect=True, interactive=True, label="書籤筆記"
                            )
                            refresh_notes = gr.Button("更新筆記清單並清除選取")
                            combined_title = gr.Textbox(
                                label="彙整標題", value="主題總筆記", interactive=True
                            )
                            merge = gr.Button("彙整選取的筆記", variant="primary")
                        with gr.Column(visible=False) as confirm_sources:
                            gr.Markdown("### 確認彙整順序與儲存位置")
                            source_order = gr.Textbox(
                                label="依下列順序彙整（歷史 Run 在前，書籤在後）",
                                interactive=False,
                                lines=4,
                                max_lines=12,
                            )
                            save_folder = gr.Dropdown(
                                [ROOT], value=ROOT, label="儲存位置", interactive=True
                            )
                            with gr.Row():
                                cancel_sources = gr.Button("取消並修改選取")
                                start_merge = gr.Button("確認並開始彙整", variant="primary")
                        saved_merge = gr.Textbox(label="總筆記儲存狀態", interactive=False, lines=1)
                        retry_save = gr.Button("重試儲存", visible=False)
                        preview = gr.Markdown()
                        download_buttons(preview)
                    gr.Markdown("### 批次轉錄影片")
                    gr.Markdown(
                        "沿用左側模型、語言、提示詞與處理選項。每部從轉錄開始，單片的執行起點不影響這裡。"
                    )
                    list_url = gr.Textbox(label="YouTube 播放清單網址（選填）")
                    expand = gr.Button("展開清單並取代下方內容")
                    lines = gr.Textbox(
                        label="影片網址或本機路徑，每行一部", lines=7, interactive=True
                    )
                    collect = gr.Checkbox(label="自動收藏每部筆記及產生的總筆記", interactive=True)
                    batch_folder = gr.Dropdown(
                        [ROOT],
                        value=ROOT,
                        allow_custom_value=True,
                        interactive=True,
                        label="系列資料夾（可直接輸入新名稱）",
                    )
                    combine = gr.Checkbox(label="完成後產生系列總筆記", interactive=True)
                    series_title = gr.Textbox(label="系列總筆記標題", value="系列總筆記")
                    control = gr.State(Control())
                    preload = gr.Checkbox(value=True, label="資源足夠時預下載下一部影片")
                    with gr.Row():
                        pause = gr.Button("暫停批次")
                        resume = gr.Button("繼續批次")
                        perf = gr.Button("匯出批次效能 CSV")
                    state_label = gr.Markdown()
                    perf_file = gr.File(label="批次效能紀錄", interactive=False)
                    pause.click(Control.pause, control, state_label, queue=False)
                    resume.click(Control.resume, control, state_label, queue=False)
                    perf.click(lambda c: export_csv(c.paths), control, perf_file, queue=False)
                    launch = gr.Button("開始批次處理", variant="primary")
                    batch_log = gr.Textbox(label="批次進度與結果", lines=8, interactive=False)
                    batch_log.change(
                        None,
                        batch_log,
                        None,
                        show_progress="hidden",
                        js=r"""(text) => {
                          const lines = (text || "").split("\n");
                          const previous = window.ffnoteBatch || [];
                          const start = previous.every((v,i) => lines[i] === v) ? previous.length : 0;
                          window.ffnoteBatch = lines;
                          for (const line of lines.slice(start))
                            if (/失敗|⚠|Whisper 停止/.test(line)) window.ffnoteError?.(line);
                        }""",
                    )
                    series_body = gr.Markdown()
                    retry_notes = gr.Button("重試本批總筆記")
                    retry_notes.click(
                        retry_batch_notes,
                        [control, whisper_address, token],
                        [batch_log, series_body],
                        **QUEUE,
                    )
                    download_buttons(series_body)
            status = gr.Markdown()
            file = gr.File(label="最新匯出（修改後請重新匯出）", interactive=False)

    book_outputs = [selected_runs, picks, folder, batch_folder]
    demo.load(None, js=(Path(__file__).parent / "core/theme.js").read_text(encoding="utf8"))
    demo.load(None, js=(Path(__file__).parent / "core/rd.js").read_text(encoding="utf8"))
    demo.load(refresh_library, None, book_outputs)
    refresh_notes.click(refresh_library, None, book_outputs)
    series_tab.select(refresh_library, None, book_outputs, show_progress="hidden")
    summary.change(lambda: "", None, saved_note, show_progress="hidden")
    add.click(save_bookmark, [folder, bookmark_title, summary, session], saved_note, **QUEUE)
    confirmation = [merge_plan, choose_sources, confirm_sources]
    storage = [unsaved_merge, saved_merge, retry_save]
    merge.click(
        prepare_merge,
        [selected_runs, picks, combined_title],
        [*confirmation, source_order, save_folder],
        **QUEUE,
    )
    cancel_sources.click(cancel_merge, None, confirmation, **QUEUE)
    start_merge.click(
        merge_bookmarks,
        [
            merge_plan,
            save_folder,
            address,
            checked,
            model,
            mode,
            preset_prompt,
            custom_prompt,
            whisper_address,
            token,
            thread_limit,
            cpu_only,
            *resource_inputs,
        ],
        [*confirmation, preview, *storage],
        **QUEUE,
    )
    retry_save.click(store_merge, unsaved_merge, storage, **QUEUE)
    expand.click(expand_list, list_url, lines)
    summarize.change(batch_options, summarize, [collect, combine])
    confirm_js = (Path(__file__).parent / "core/confirm.js").read_text(encoding="utf8")
    confirm_js = confirm_js.replace("__STAGES__", json.dumps(STAGES, ensure_ascii=False))
    confirm_inputs = [
        stage,
        whisper,
        whisper_address,
        model,
        address,
        script,
        correct,
        summarize,
        translate,
        target,
        detect,
        mode,
        preset_prompt,
        thread_limit,
        cpu_only,
        *resource_inputs,
    ]
    confirmed_single = gr.Textbox(visible=False)
    confirmed_batch = gr.Textbox(visible=False)
    for button, signal, is_batch in (
        (submit, confirmed_single, False),
        (launch, confirmed_batch, True),
    ):
        button.click(
            None,
            confirm_inputs + ([lines, collect, batch_folder, combine, preload] if is_batch else []),
            signal,
            js=confirm_js.replace("__BATCH__", json.dumps(is_batch)),
            queue=False,
            trigger_mode="once",
            show_progress="hidden",
        )
    confirmed_batch.change(
        lambda m, a, c: preflight(m, a, c, "auto"), [model, address, checked], warning
    ).success(
        lambda msg: msg,
        warning,
        warning,
        js="(msg) => { if (msg) window.alert(msg); return [msg]; }",
    ).success(
        batch,
        [
            control,
            preload,
            lines,
            collect,
            batch_folder,
            combine,
            series_title,
            whisper_address,
            token,
            topic,
            whisper,
            model,
            address,
            checked,
            script,
            correct,
            summarize,
            mode,
            preset_role,
            custom_role,
            preset_prompt,
            custom_prompt,
            translate,
            target,
            detect,
            speaker_names,
            thread_limit,
            cpu_only,
            *resource_inputs,
        ],
        [batch_log, series_body],
        **QUEUE,
    ).then(refresh_runs, None, runs).then(refresh_library, None, book_outputs)
    boxes = [item[0] for item in editors.values()]
    model_outputs = [model, connection, checked]
    address.input(address_changed, address, model_outputs, show_progress="hidden")
    refresh.click(refresh_model, [address, model], model_outputs)
    # Keep preferences scoped to this browser and origin. Never include input media or tokens.
    preferences = {
        "resource_mode": resource_mode,
        "cap": cap,
        "reserve": reserve,
        "ram_floor": ram_floor,
        "shared": shared,
        "thread_limit": thread_limit,
        "cpu_only": cpu_only,
        "whisper": whisper,
        "script": script,
        "whisper_address": whisper_address,
        "address": address,
        "model": model,
        "correct": correct,
        "summarize": summarize,
        "translate": translate,
        "target": target,
        "mode": mode,
        "preset_role": preset_role,
        "preset_prompt": preset_prompt,
        "custom_role": custom_role,
        "custom_prompt": custom_prompt,
    }
    stored = gr.Textbox(visible=False)
    demo.load(
        restore_preferences,
        stored,
        [*preferences.values(), connection, checked, simple, advanced],
        js=LOAD_PREFERENCES,
        show_progress="hidden",
    )
    for key, field in preferences.items():
        field.change(
            None,
            field,
            None,
            js=SAVE_PREFERENCE.replace("FIELD_NAME", key),
            queue=False,
        )
    gr.Markdown(
        "此瀏覽器會記住語言、模型、API 位址與提示詞等偏好。影片來源、主題與 Token 不作為預設值。"
    )
    demo.load(refresh_runs, None, runs)
    reload_runs.click(refresh_runs, None, runs)
    load_outputs = [
        session,
        source,
        topic,
        whisper,
        script,
        stage,
        *boxes,
        diff,
        summary,
        file,
        status,
        timings,
    ]
    load.click(
        lambda selection, a, m: load_run(selection, None, a, m),
        [runs, address, model],
        load_outputs,
        **QUEUE,
    )
    import_button.click(
        lambda path, a, m: load_run(None, path, a, m),
        [upload, address, model],
        load_outputs,
        **QUEUE,
    )
    confirmed_single.change(preflight, [model, address, checked, stage], warning).success(
        lambda msg: msg,
        warning,
        warning,
        js="(msg) => { if (msg) window.alert(msg); return [msg]; }",
    ).success(
        start,
        [
            session,
            stage,
            whisper_address,
            token,
            source,
            topic,
            whisper,
            model,
            address,
            checked,
            script,
            correct,
            summarize,
            mode,
            preset_role,
            custom_role,
            preset_prompt,
            custom_prompt,
            translate,
            target,
            detect,
            speaker_names,
            thread_limit,
            cpu_only,
            *resource_inputs,
            *boxes,
        ],
        [session, *boxes, diff, summary, file, status, runs, stage, timings],
        **QUEUE,
    )
    for name, (box, undo, redo, download) in editors.items():
        box.input(
            partial(autosave, name),
            [session, box],
            status,
            trigger_mode="multiple",
            show_progress="hidden",
            **QUEUE,
        )
        for button, action in ((undo, "undo"), (redo, "redo")):
            event = button.click(partial(history, name, action), [session, box], box, **QUEUE)
            if name == "corrected":
                event.then(
                    update_notes,
                    [
                        session,
                        *boxes[1:],
                        address,
                        whisper_address,
                        token,
                        thread_limit,
                        cpu_only,
                        *resource_inputs,
                    ],
                    [summary, boxes[2], timings],
                    **QUEUE,
                )
        download.click(partial(export, name), [session, box], file, **QUEUE)
    boxes[1].blur(
        update_notes,
        [
            session,
            *boxes[1:],
            address,
            whisper_address,
            token,
            thread_limit,
            cpu_only,
            *resource_inputs,
        ],
        [summary, boxes[2], timings],
        **QUEUE,
    )

    # Hidden trigger retains the named Gradio API and its original input order.
    gr.Button(visible=False).click(
        process_pipeline,
        [source, topic, whisper, model],
        [boxes[0], boxes[1], diff, summary],
        api_name="process_pipeline",
        **QUEUE,
    )

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
