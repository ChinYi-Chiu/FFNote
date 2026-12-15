from functools import partial

import gradio as gr

from core.corrector import get_ollama_models
from core.ollama import list_models, normalize_endpoint
from core.pipeline import OFFLINE, Pipeline, Settings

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
    value = current if current in choices else next(iter(choices), None)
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


def preflight(model, address, checked):
    endpoint = checked_endpoint(address, checked)
    return "" if model in get_ollama_models(endpoint) else OFFLINE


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


def start(
    pipeline,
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
    raw,
    corrected,
    translated,
    progress=gr.Progress(),  # noqa: B008
):
    pipeline = pipeline or Pipeline()
    advanced = mode == "進階版"
    role = custom_role.strip() if advanced else preset_role
    if advanced and (len(role) > 60 or len(role.splitlines()) > 1):
        raise gr.Error("校正角色請使用 60 字以內的單行領域名稱。")
    if translate and not (target or "").strip():
        raise gr.Error("請填寫翻譯語言。")
    prompt = custom_prompt.strip() if advanced else PROMPTS[preset_prompt]
    settings = Settings(
        topic,
        model,
        script,
        correct,
        summarize,
        role,
        prompt,
        target if translate else "",
        address=checked_endpoint(address, checked),
    )
    try:
        for name, text in zip(TRACKS, (raw, corrected, translated)):
            save(pipeline, name, text)
        pipeline.run(source, whisper, settings, progress, gr.Warning)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (
        pipeline,
        *(pipeline.text(name) for name in TRACKS),
        pipeline.diff,
        pipeline.summary,
        None,
        "",
    )


def update_notes(pipeline, corrected, translated, address, progress=gr.Progress()):  # noqa: B008
    try:
        save(pipeline, "corrected", corrected)
        if not pipeline or not pipeline.dirty:
            return gr.skip(), gr.skip()
        save(pipeline, "translated", translated)
        if normalize_endpoint(address) != pipeline.settings.address:
            gr.Warning("已暫存修改。Ollama 位址已變更，請檢查模型並按開始以更新筆記與翻譯。")
            return gr.skip(), gr.skip()
        pipeline.downstream(progress, gr.Warning)
        return pipeline.summary, pipeline.text("translated")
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


# Serialize file edits and node changes, including events from different controls.
QUEUE = {"concurrency_id": "pipeline", "concurrency_limit": 1}
with gr.Blocks(title="FFNote") as demo:
    session = gr.State(None)
    warning = gr.Textbox(visible=False)
    gr.Markdown("# 🎙️ FFNote · 語音轉錄與筆記")
    with gr.Row():
        with gr.Column(scale=2):
            source = gr.Textbox(label="YouTube 網址或本機音訊路徑")
            topic = gr.Textbox(label="影片主題 / 領域知識")
            with gr.Row():
                whisper = gr.Dropdown(
                    ["large-v3-turbo", "large-v3", "medium", "small"],
                    value="large-v3-turbo",
                    label="Whisper 模型",
                )
                script = gr.Radio(["繁體中文", "簡體中文"], value="繁體中文", label="逐字稿")
            checked = gr.State("")
            address = gr.Textbox(
                label="Ollama API 位址",
                value="",
                placeholder="http://192.168.1.10:11434",
                info="留空使用本機。指定伺服器後，啟用的 LLM 功能會將文字傳送至該位址。",
            )
            refresh = gr.Button("檢查模型")
            connection = gr.Textbox(label="Ollama 連線狀態", interactive=False)
            model = gr.Dropdown([], value=None, label="Ollama 模型", interactive=True)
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
            submit = gr.Button("開始轉錄與筆記生成", variant="primary")
        with gr.Column(scale=3):
            with gr.Tabs():
                editors = {name: editor(name, label) for name, label in TRACKS.items()}
                with gr.Tab("修正紀錄"):
                    diff = gr.Textbox(label="差異", lines=12, interactive=False)
                with gr.Tab("全片重點筆記"):
                    summary = gr.Markdown()
            status = gr.Markdown()
            file = gr.File(label="最新匯出（修改後請重新匯出）", interactive=False)

    boxes = [item[0] for item in editors.values()]
    model_outputs = [model, connection, checked]
    address.input(address_changed, address, model_outputs, show_progress="hidden")
    refresh.click(refresh_model, [address, model], model_outputs)
    demo.load(refresh_model, [address, model], model_outputs)
    submit.click(preflight, [model, address, checked], warning).success(
        lambda msg: msg,
        warning,
        warning,
        js="(msg) => { if (msg) window.alert(msg); return [msg]; }",
    ).then(
        start,
        [
            session,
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
            *boxes,
        ],
        [session, *boxes, diff, summary, file, status],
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
                    update_notes, [session, *boxes[1:], address], [summary, boxes[2]], **QUEUE
                )
        download.click(partial(export, name), [session, box], file, **QUEUE)
    boxes[1].blur(update_notes, [session, *boxes[1:], address], [summary, boxes[2]], **QUEUE)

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
