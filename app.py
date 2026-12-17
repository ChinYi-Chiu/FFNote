import json
from base64 import b64encode
from functools import partial

import gradio as gr

from core.corrector import get_ollama_models
from core.library import Library, synthesize
from core.notes_export import SCOPES, render_pdf, select_notes
from core.ollama import list_models, normalize_endpoint
from core.pipeline import OFFLINE, SCRIPTS, STAGES, Pipeline, Settings
from core.remote_whisper import check_server
from core.runs import available, restore, restore_visible
from core.series import playlist, run_series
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
TRACKS = {"raw": "原始逐字稿", "corrected": "校正後逐字稿", "translated": "翻譯後逐字稿"}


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
        url_or_file, whisper_model_name, Settings(topic, ollama_model_name), progress, gr.Warning
    )
    return pipeline.text("raw"), pipeline.text("corrected"), pipeline.diff, pipeline.summary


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
):
    advanced = mode == "進階版"
    role = custom_role.strip() if advanced else preset_role
    if advanced and (len(role) > 60 or len(role.splitlines()) > 1):
        raise gr.Error("校正角色請使用 60 字以內的單行領域名稱。")
    if stage == "correct_only":
        translate = False
        summarize = False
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


def update_notes(pipeline, corrected, translated, address, progress=gr.Progress()):  # noqa: B008
    try:
        save(pipeline, "corrected", corrected)
        if not pipeline or not pipeline.dirty:
            return gr.skip(), gr.skip(), gr.skip()
        save(pipeline, "translated", translated)
        if normalize_endpoint(address) != pipeline.settings.address:
            gr.Warning("已暫存修改。Ollama 位址已變更，請檢查模型並按開始以更新筆記與翻譯。")
            return gr.skip(), gr.skip(), gr.skip()
        pipeline.downstream(progress, gr.Warning)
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
ALL = "全部資料夾"


def refresh_library(selected=ALL, query=""):
    folders, choices = library.index(None if selected == ALL else selected)
    if selected not in folders and selected != ALL:
        selected = ALL
        folders, choices = library.index()
    choices = [
        (label, key) for label, key in choices if query.strip().casefold() in label.casefold()
    ]
    return (
        gr.update(choices=[ALL, *folders], value=selected if selected in folders else ALL),
        gr.update(
            choices=choices,
            value=[],
            label=f"找到 {len(choices)} 份筆記 · 勾選一份閱讀，多份可彙整",
        ),
        gr.update(choices=folders),
        gr.update(choices=folders),
        gr.update(choices=folders),
        gr.update(choices=folders),
        gr.update(value=query),
    )


def prepare_delete(keys, selected, whole):
    try:
        plan = library.deletion(keys, selected if whole else None)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    folder_name, rows = plan
    heading = f"整個「{folder_name}」資料夾（含搜尋未顯示的筆記）" if whole else "勾選的書籤"
    message = (
        f"即將永久刪除{heading}，共 {len(rows)} 份。歷史 Run 和其他副本會保留。\n"
        + "\n".join(f"• {f} ／ {t}" for _, f, t in rows)
    )
    return plan, gr.update(visible=True), message


def delete_bookmarks(plan):
    try:
        count = library.delete(plan)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (
        *refresh_library(),
        f"已刪除 {count} 份書籤。歷史 Run 已保留。",
        None,
        gr.update(visible=False),
        "",
        "",
    )


def save_bookmark(folder, title, body):
    try:
        library.save(folder, title, body)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (*refresh_library(folder.strip()), f"已收藏「{title}」到「{folder}」。")


def move_bookmarks(keys, folder):
    try:
        library.move(keys, folder)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (*refresh_library(folder.strip()), f"已移動 {len(keys)} 份筆記。")


def open_bookmark(keys):
    if not keys or len(keys) != 1:
        raise gr.Error("請只勾選一份筆記來閱讀。")
    return library.read(keys)[0]


def merge_bookmarks(
    keys,
    title,
    address,
    checked,
    model,
    mode,
    preset,
    custom,
    thread_limit,
    cpu_only,
    progress=gr.Progress(),  # noqa: B008
):
    endpoint = checked_endpoint(address, checked)
    try:
        items = library.read(keys)
        if len(items) < 2:
            raise ValueError("請至少勾選兩份筆記。")
        return title, synthesize(
            items,
            title,
            endpoint,
            model,
            progress,
            prompt=custom if mode == "進階版" else PROMPTS[preset],
            threads=thread_limit,
            cpu_only=cpu_only,
        )
    except Exception as exc:
        raise gr.Error(f"彙整失敗 · {exc}") from exc


def batch(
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
    )
    if collect and not (folder or "").strip():
        raise gr.Error("請輸入收藏用的資料夾名稱。")
    try:
        yield from run_series(
            lines,
            whisper,
            token,
            settings,
            folder.strip() if collect else "",
            combine,
            title,
            library,
            progress,
        )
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
with gr.Blocks(title="FFNote") as demo:
    session = gr.State(None)
    warning = gr.Textbox(visible=False)
    gr.HTML(
        """<style>#book-list {max-height: 340px; overflow-y: auto} #book-list label:has(input[type=checkbox]) {width:100%; padding:9px; border-bottom:1px solid var(--border-color-primary); overflow-wrap:anywhere} </style>"""
    )
    gr.Markdown("# 🎙️ FFNote · 語音轉錄與筆記")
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
                [], value=None, label="Ollama 模型", interactive=True, allow_custom_value=True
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
                        label="總結需求", lines=4, placeholder="例如：依照發言順序整理會議決議"
                    )
                mode.change(
                    lambda m: (gr.update(visible=m == "簡易版"), gr.update(visible=m == "進階版")),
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
                info="從校正或後續步驟開始時使用畫面上的稿件，忽略影片欄位。指定單一步驟時會強制執行該步驟。",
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
                with gr.Tab("修正紀錄"):
                    diff = gr.Textbox(label="差異", lines=12, interactive=False)
                with gr.Tab("全片重點筆記"):
                    scope = gr.Radio(list(SCOPES), value="整份輸出", label="筆記輸出範圍")
                    with gr.Row():
                        pdf_button = gr.Button("下載 PDF", variant="primary")
                        md_button = gr.Button("下載 Markdown（MD）")
                    summary = gr.Markdown()
                    for button, ext in ((pdf_button, "pdf"), (md_button, "md")):
                        download_data = gr.JSON(visible=False)
                        button.click(
                            partial(export_notes, ext), [summary, scope], download_data
                        ).success(None, download_data, None, js=DOWNLOAD_NOTES)
                with gr.Tab("書籤"):
                    with gr.Accordion("＋ 收藏目前的全片筆記", open=False):
                        gr.Markdown("要收藏以前的筆記，請先在左側載入歷史 Run。")
                        with gr.Row():
                            folder = gr.Dropdown(
                                [],
                                value="我的筆記",
                                allow_custom_value=True,
                                interactive=True,
                                label="收藏到（可輸入新資料夾）",
                            )
                            bookmark_title = gr.Textbox(
                                label="單片書籤標題", placeholder="留空沿用影片名稱"
                            )
                        add = gr.Button("收藏目前的全片筆記", variant="primary")
                    book_status = gr.Markdown()
                    with gr.Row():
                        browse = gr.Dropdown([ALL], value=ALL, label="瀏覽資料夾", interactive=True)
                        search = gr.Textbox(
                            label="搜尋書籤", placeholder="輸入關鍵字", interactive=True
                        )
                        reload_books = gr.Button("清除篩選", size="sm", scale=0)
                    picks = gr.CheckboxGroup(
                        [], label="我的筆記", interactive=True, elem_id="book-list"
                    )
                    with gr.Row():
                        view = gr.Button("閱讀選取的筆記")
                        select_all = gr.Button("全選搜尋結果")
                        clear = gr.Button("取消全選")
                    with gr.Accordion("移動或刪除", open=False):
                        destination = gr.Dropdown(
                            [],
                            allow_custom_value=True,
                            interactive=True,
                            label="移到哪個資料夾？可輸入新名稱",
                        )
                        move = gr.Button("移動勾選的筆記")
                        with gr.Row():
                            remove = gr.Button("刪除勾選的筆記", variant="stop")
                            remove_folder = gr.Button("刪除目前資料夾", variant="stop")
                        pending = gr.State(None)
                        with gr.Group(visible=False) as confirmation:
                            warning_text = gr.Textbox(
                                label="請核對刪除清單", interactive=False, lines=4
                            )
                            with gr.Row():
                                cancel = gr.Button("取消")
                                confirm = gr.Button("確認永久刪除", variant="stop")
                    gr.Markdown("### 總筆記與閱讀區\n勾選至少兩份筆記，依左側提示詞設定彙整。")
                    with gr.Row():
                        combined_title = gr.Textbox(
                            label="筆記標題", value="主題總筆記", interactive=True
                        )
                        merge = gr.Button("將勾選項目彙整為總筆記", variant="primary")
                    preview = gr.Markdown()
                    download_buttons(preview)
                    with gr.Row():
                        save_folder = gr.Dropdown(
                            [],
                            value="我的筆記",
                            allow_custom_value=True,
                            interactive=True,
                            label="另存到（可輸入新資料夾）",
                        )
                        keep = gr.Button("收藏閱讀區筆記")
                with gr.Tab("系列批次"):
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
                        [],
                        value="系列筆記",
                        allow_custom_value=True,
                        interactive=True,
                        label="系列資料夾（可直接輸入新名稱）",
                    )
                    combine = gr.Checkbox(label="完成後產生系列總筆記", interactive=True)
                    series_title = gr.Textbox(label="系列總筆記標題", value="系列總筆記")
                    launch = gr.Button("開始批次處理", variant="primary")
                    batch_log = gr.Textbox(label="批次進度與結果", lines=8, interactive=False)
                    series_body = gr.Markdown()
                    download_buttons(series_body)
            status = gr.Markdown()
            file = gr.File(label="最新匯出（修改後請重新匯出）", interactive=False)

    book_outputs = [browse, picks, folder, batch_folder, destination, save_folder, search]
    demo.load(refresh_library, None, book_outputs)
    reload_books.click(refresh_library, None, book_outputs)
    browse.input(refresh_library, [browse, search], book_outputs)
    search.input(
        lambda f, q: refresh_library(f, q)[1], [browse, search], picks, show_progress="hidden"
    )
    select_all.click(
        lambda f, q: [
            k
            for label, k in library.index(None if f == ALL else f)[1]
            if q.strip().casefold() in label.casefold()
        ],
        [browse, search],
        picks,
    )
    clear.click(list, None, picks)
    for button, whole in [(remove, False), (remove_folder, True)]:
        button.click(
            partial(prepare_delete, whole=whole),
            [picks, browse],
            [pending, confirmation, warning_text],
            **QUEUE,
        )
    cancel.click(lambda: (None, gr.update(visible=False)), None, [pending, confirmation])
    confirm.click(
        delete_bookmarks,
        pending,
        [*book_outputs, book_status, pending, confirmation, preview, warning_text],
        **QUEUE,
    )
    add.click(
        lambda f, t, b, p: save_bookmark(
            f,
            t.strip()
            or (p.media_title or p.settings.topic or p.source if p else "")
            or "未命名筆記",
            b,
        ),
        [folder, bookmark_title, summary, session],
        [*book_outputs, book_status],
        **QUEUE,
    )
    move.click(move_bookmarks, [picks, destination], [*book_outputs, book_status], **QUEUE)
    view.click(open_bookmark, picks, [combined_title, preview])
    merge.click(
        merge_bookmarks,
        [
            picks,
            combined_title,
            address,
            checked,
            model,
            mode,
            preset_prompt,
            custom_prompt,
            thread_limit,
            cpu_only,
        ],
        [combined_title, preview],
        **QUEUE,
    )
    keep.click(
        save_bookmark, [save_folder, combined_title, preview], [*book_outputs, book_status], **QUEUE
    )
    expand.click(expand_list, list_url, lines)
    summarize.change(batch_options, summarize, [collect, combine])
    launch.click(
        lambda m, a, c: preflight(m, a, c, "auto"), [model, address, checked], warning
    ).success(
        lambda msg: msg,
        warning,
        warning,
        js="(msg) => { if (msg) window.alert(msg); return [msg]; }",
    ).success(
        batch,
        [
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
        field.change(None, field, None, js=SAVE_PREFERENCE.replace("FIELD_NAME", key), queue=False)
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
    submit.click(preflight, [model, address, checked, stage], warning).success(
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
                    [session, *boxes[1:], address],
                    [summary, boxes[2], timings],
                    **QUEUE,
                )
        download.click(partial(export, name), [session, box], file, **QUEUE)
    boxes[1].blur(
        update_notes, [session, *boxes[1:], address], [summary, boxes[2], timings], **QUEUE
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
