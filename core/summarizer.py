# core/summarizer.py
import json
import re
from typing import Any

from requests import HTTPError, RequestException

from core.guard import active
from core.ollama import chat, normalize_endpoint
from core.resilience import checkpoints, gate
from core.synthesis import compose
from core.timing import report, step

DEFAULT_MODEL = "qwen3.5:4b"


def clean_json_string(text: str) -> str:
    """清理 Markdown 的 ```json codeblock"""
    text = re.sub(r"^```json\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^```\s*", "", text, flags=re.MULTILINE)
    return text.strip()


CHUNK_NOTE_SYSTEM_PROMPT = r"""
你是一個嚴謹的技術筆記整理專家。
請針對輸入的影片逐字稿區塊進行「重點筆記提煉」。

輸出規則：
1. 提煉出 2~4 個核心要點（Bullet points）。
2. 標註出現的關鍵技術名詞或核心概念。
3. 輸出格式必須為純 JSON，不可帶任何 Markdown 標籤。

4. 公式和檔案路徑中的反斜線必須以兩個反斜線表示，例如 "\\alpha"、"C:\\Users"。

JSON 格式範例:
{
  "summary_points": ["重點一...", "重點二..."],
  "keywords": ["名詞A", "名詞B"]
}
"""

FINAL_SYNTHESIS_SYSTEM_PROMPT = r"""
你是一位高級技術文案主筆。請根據以下多個逐字稿分段筆記，彙整成一份結構完整、清晰易讀的「影片全片技術摘要筆記」。

請包含以下章節格式（Markdown）：
1. 📌 全片核心概述 (100-200字)
2. 🔑 關鍵主題與技術重點 (分點詳細說明)
3. 💡 總結與核心價值
"""


NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary_points": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary_points", "keywords"],
    "additionalProperties": False,
}


# Consume valid pairs first, so an already escaped backslash is never doubled.
_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("分段筆記編號重複")
    return result


def _decode(content, reject_duplicates=False):
    if not isinstance(content, str):
        raise TypeError("模型沒有回傳筆記文字")
    text = clean_json_string(content)
    try:
        data = json.loads(text, object_pairs_hook=_unique if reject_duplicates else None)
    except json.JSONDecodeError:
        repaired = _ESCAPE.sub(lambda m: "\\\\" if m[0] == "\\" else m[0], text)
        if repaired == text:
            raise
        data = json.loads(repaired, object_pairs_hook=_unique if reject_duplicates else None)

    return data


def parse_note(content):
    return _validate(_decode(content))


def _validate(data):
    if not isinstance(data, dict) or not data.get("summary_points"):
        raise ValueError("分段筆記缺少重點")
    for key in ("summary_points", "keywords"):
        values = data.get(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"分段筆記欄位 {key} 應為文字清單")
    return data


def request_note(address, payload):
    for output_format in (NOTE_SCHEMA, "json"):
        try:
            res = chat(address, {**payload, "format": output_format}, 300)
        except HTTPError as exc:
            if (
                output_format is NOTE_SCHEMA
                and exc.response is not None
                and exc.response.status_code == 400
            ):
                continue
            raise
        try:
            data = res.json()
            if data.get("done_reason") == "length":
                raise ValueError("分段回應遭截斷")
            return parse_note(data["message"]["content"])
        except (ValueError, KeyError, TypeError) as exc:
            if output_format == "json":
                raise ValueError("重試後仍未取得有效的 JSON 筆記") from exc


def summarize_single_chunk(
    chunk: dict[str, Any],
    topic: str = "",
    model_name: str = DEFAULT_MODEL,
    prompt: str = "",
    strict: bool = False,
    address: str = "",
) -> dict[str, Any]:
    text = chunk.get("corrected_text", chunk.get("text", ""))

    user_prompt = f"""
【影片主題】{topic if topic else "未指定"}
【逐字稿區塊 ({chunk.get("start", 0):.1f}s -> {chunk.get("end", 0):.1f}s)】
{text}
"""
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": CHUNK_NOTE_SYSTEM_PROMPT
                + "\n提煉重點時參考需求，保持 JSON 格式："
                + prompt,
            },
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }

    try:
        data = request_note(address, payload)
    except Exception as e:
        if strict:
            raise ValueError(f"第 {chunk.get('chunk_id', '?')} 段筆記生成失敗：{e}") from e
        data = {"summary_points": [f"筆記生成失敗: {e!s}"], "keywords": []}

    return {
        "chunk_id": chunk.get("chunk_id"),
        "start": chunk.get("start"),
        "end": chunk.get("end"),
        "summary_points": data.get("summary_points", []),
        "keywords": data.get("keywords", []),
    }


def summarize_chunks(
    corrected_chunks: list[dict[str, Any]],
    topic: str = "",
    model_name: str = DEFAULT_MODEL,
    prompt: str = "",
    strict: bool = False,
    address: str = "",
) -> dict[str, Any]:
    inputs = [
        corrected_chunks,
        topic,
        model_name,
        prompt,
        address,
        CHUNK_NOTE_SYSTEM_PROMPT,
        strict,
    ]
    with checkpoints("chunks", inputs) as resume:
        return _summarize(corrected_chunks, topic, model_name, prompt, strict, address, resume)


def _group_payload(chunks, start, topic, model, prompt):
    system = (
        "逐段獨立整理技術筆記，依照輸入的每個編號分別輸出 JSON。禁止合併、跨段引用或省略編號。"
        "每段各列 2～4 個具體重點 summary_points 和關鍵詞 keywords，保留數字、步驟和例子。"
        "使用者需求：" + prompt
    )
    entries = {}
    for index, chunk in enumerate(chunks, start):
        entries[str(index)] = chunk.get("corrected_text", chunk.get("text", ""))
        content = json.dumps(entries, ensure_ascii=False)
        # UTF-8 bytes conservatively bound input. Leave room for output and chat template.
        if len((system + topic + content).encode()) > 4300:
            del entries[str(index)]
            break
    if len(entries) < 2:
        return None
    schema = {
        "type": "object",
        "properties": {k: NOTE_SCHEMA for k in entries},
        "required": list(entries),
        "additionalProperties": False,
    }
    return {
        "model": model,
        "stream": False,
        "think": False,
        "format": schema,
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,
            "num_predict": min(3328, len(entries) * 1408),
        },
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"主題 {topic}\n" + json.dumps(entries, ensure_ascii=False),
            },
        ],
    }


def _request_group(address, payload):
    data = chat(address, payload, 300, speculative=True).json()
    if data.get("done_reason") == "length":
        return {}
    rows = _decode(data["message"]["content"], reject_duplicates=True)
    expected = payload["format"]["required"]
    if not isinstance(rows, dict) or not rows.keys() <= set(expected):
        return {}
    valid = {}
    for key, row in rows.items():
        try:
            note = _validate(row)
            points = note["summary_points"]
            if len({p.strip() for p in points if p.strip()}) >= 2 and "keywords" in note:
                valid[int(key)] = note
        except ValueError:
            continue
    return valid


def _can_group(address, model):
    guard = active.get()
    if not guard or guard.group_failed or guard.budget.background:
        return False
    endpoint = normalize_endpoint(address)
    guard.plan(endpoint, model)
    return guard.group_notes


def _generate_notes(chunks, topic, model, prompt, strict, address, resume):
    # Load checkpoints first so no completed chunk is sent to the model again.
    notes = [resume(i) for i in range(len(chunks))]
    for i, chunk in enumerate(chunks):
        if notes[i] is not None:
            continue
        gate()
        label = f"分段筆記 {i + 1}/{len(chunks)}"
        report(0.75 + 0.07 * i / len(chunks), label)
        if strict and i + 1 < len(chunks) and notes[i + 1] is None and _can_group(address, model):
            end = i + 2
            if end < len(chunks) and notes[end] is None:
                end += 1
            payload = _group_payload(chunks[i:end], i, topic, model, prompt)
            if payload:
                count = len(payload["format"]["required"])
                with step(f"分段筆記 {i + 1}–{i + count}/{len(chunks)}"):
                    try:
                        results = _request_group(address, payload)
                    except (RequestException, ValueError, TypeError, KeyError, AttributeError):
                        results = {}
                    if len(results) != count:
                        active.get().group_failed = True
                    for index, result in results.items():
                        source = chunks[index]
                        note = {k: source.get(k) for k in ("chunk_id", "start", "end")}
                        note.update(
                            summary_points=result["summary_points"], keywords=result["keywords"]
                        )
                        notes[index] = resume(index, lambda note=note: note)
        if notes[i] is None:
            with step(label):
                notes[i] = resume(
                    i,
                    lambda chunk=chunk: summarize_single_chunk(
                        chunk,
                        topic=topic,
                        model_name=model,
                        prompt=prompt,
                        strict=strict,
                        address=address,
                    ),
                )
    return notes


def _summarize(corrected_chunks, topic, model_name, prompt, strict, address, resume):
    chunk_notes = _generate_notes(
        corrected_chunks, topic, model_name, prompt, strict, address, resume
    )
    all_points_text = []
    for note in chunk_notes:
        points_str = "\n".join([f"- {p}" for p in note["summary_points"]])
        all_points_text.append(
            f"### [Chunk {note['chunk_id']:03d}] ({note['start']:.1f}s - {note['end']:.1f}s)\n{points_str}"
        )

    try:
        final_summary = integrate_notes(all_points_text, topic, model_name, prompt, address)
    except Exception as exc:
        if strict:
            raise IncompleteSummary(chunk_notes, str(exc)) from exc
        final_summary = f"全片彙整失敗: {exc!s}"
    return {"chunk_notes": chunk_notes, "final_summary": final_summary}


def integrate_notes(parts, topic, model_name, prompt, address):
    system = (
        ("根據分段筆記以 Markdown 撰寫摘要，遵循以下需求：" + prompt)
        if prompt
        else FINAL_SYNTHESIS_SYSTEM_PROMPT
    )
    return compose(parts, system, topic, address, model_name, chat, 0.83)[0]


class IncompleteSummary(ValueError):
    def __init__(self, notes, error):
        super().__init__(error)
        self.notes = notes
