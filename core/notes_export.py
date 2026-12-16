"""Export the currently displayed FFNote Markdown, including saved Runs."""

import os
import re
from pathlib import Path

SCOPES = {"整份輸出": "full", "只輸出重點整理": "summary", "只輸出分段筆記": "segments"}
_BOUNDARY = re.compile(r"^---[ \t]*\r?\n(?=# (?:🧩 )?分段詳細筆記[ \t]*\r?$)", re.MULTILINE)


def select_notes(markdown, scope):
    if not markdown or not markdown.strip():
        raise ValueError("尚無筆記。請先生成筆記或載入有筆記的 Run。")
    if scope not in SCOPES:
        raise ValueError("請選擇輸出範圍。")
    if SCOPES[scope] == "full":
        return markdown
    matches = list(_BOUNDARY.finditer(markdown))
    if not matches:
        raise ValueError("找不到分段筆記標題，請改用整份輸出。")
    boundary = matches[-1]
    if SCOPES[scope] == "summary":
        return markdown[: boundary.start()].rstrip() + "\n"
    return markdown[boundary.end() :]


def font_file():
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    fonts = [
        (windows / "msjh.ttc", 0),
        (windows / "msyh.ttc", 0),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 3),
        (Path("/System/Library/Fonts/PingFang.ttc"), 0),
    ]
    if os.getenv("FFNOTE_FONT"):
        fonts.insert(0, (Path(os.environ["FFNOTE_FONT"]), 0))
    for path, index in fonts:
        if path.is_file():
            return path, index
    raise ValueError(
        "找不到中文字型。請安裝微軟正黑體或 Noto Sans CJK，或設定 FFNOTE_FONT 字型路徑。"
    )


def render_pdf(markdown):
    try:
        from fpdf import FPDF
        from markdown_it import MarkdownIt
    except ImportError as exc:
        raise ValueError("請先安裝新版 requirements-client.txt，再重新啟動 FFNote。") from exc

    class NotesPDF(FPDF):
        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", size=9)
            self.set_text_color(88, 105, 120)
            self.cell(0, 6, f"FFNote     /     {self.page_no()}", align="R")

    pdf = NotesPDF(format="A4")
    font, index = font_file()
    pdf.add_font("Notes", fname=font, collection_font_number=index)
    pdf.set_margins(19, 18, 19)
    pdf.set_auto_page_break(True, 20)
    pdf.add_page()
    pdf.set_title("FFNote 筆記")

    def line(text, level=0, indent=0):
        text = re.sub(r"[📝🧩⏱📌🔑💡📚🎙️]", "", text).strip()
        if not text:
            return
        if level:
            if pdf.will_page_break(26):
                pdf.add_page()
            pdf.ln(3)
        pdf.set_x(pdf.l_margin + indent)
        size = {1: 19, 2: 15, 3: 13, 4: 12}.get(level, 11)
        pdf.set_font("Notes", size=size)
        pdf.set_text_color(*((15, 85, 107) if level else (32, 45, 59)))
        pdf.multi_cell(0, size * 0.56, text, wrapmode="CHAR", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    heading = 0
    lists = []
    marker = ""
    # Parse Markdown locally without loading links, images or HTML.
    for token in MarkdownIt("commonmark", {"html": False}).parse(markdown):
        kind = token.type
        if kind == "heading_open":
            heading = int(token.tag[1:])
        elif kind == "heading_close":
            heading = 0
        elif kind in ("ordered_list_open", "bullet_list_open"):
            lists.append(int(token.attrGet("start") or 1) if kind == "ordered_list_open" else None)
        elif kind in ("ordered_list_close", "bullet_list_close"):
            lists.pop()
        elif kind == "list_item_open":
            marker = "• "
            if lists[-1] is not None:
                marker = f"{lists[-1]}. "
                lists[-1] += 1
        elif kind == "inline":
            text = "".join(
                "\n" if child.type in ("softbreak", "hardbreak") else child.content
                for child in token.children
            )
            line(marker + text, heading, 4 * len(lists))
            marker = ""
        elif kind in ("fence", "code_block"):
            line(token.content, indent=4)
        elif kind == "hr":
            pdf.ln(2)
            pdf.set_draw_color(184, 205, 213)
            pdf.line(pdf.l_margin, pdf.y, pdf.w - pdf.r_margin, pdf.y)
    return bytes(pdf.output())
