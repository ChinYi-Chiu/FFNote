"""Pack intact sections into bounded prompts and keep detailed first-pass notes."""

from core.guard import context_size
from core.resilience import checkpoints
from core.timing import report, step


def pack(parts, budget):
    groups = []
    for part in parts:
        while len(part.encode()) > budget:
            end = len(part.encode()[:budget].decode(errors="ignore"))
            boundary = max(part.rfind(mark, 0, end) for mark in ("\n", "。", "！", "？", ". "))
            cut = boundary + 1 if boundary > end // 2 else end
            groups.append(part[:cut])
            part = part[cut:]
        if not part:
            continue
        if groups and len((groups[-1] + "\n\n" + part).encode()) <= budget:
            groups[-1] += "\n\n" + part
        else:
            groups.append(part)
    return groups


def compose(parts, system, topic, address, model, chat, position=0.95):
    ctx = context_size(address, model)
    with checkpoints("merge", [parts, system, topic, address, model, ctx]) as resume:
        return _compose(parts, system, topic, address, model, chat, position, resume)


def _compose(parts, system, topic, address, model, chat, position, resume):
    # UTF-8 bytes bound the input conservatively even for mixed scripts/formulae.
    ctx = context_size(address, model)
    budget = (2050 if ctx == 4096 else 4650) - len((system + topic).encode())
    if budget < 1200:
        raise ValueError("主題或提示詞太長，請縮短後再試。")
    groups = pack(parts, budget)
    if not groups:
        raise ValueError("沒有可整合的內容。")
    detail = []
    level = 1
    retry = False
    while True:
        multiple = len(groups) > 1
        results = []
        for i, chunk in enumerate(groups, 1):
            label = f"整合筆記 · 第 {level} 輪 {i}/{len(groups)}"
            if retry:
                label += "（重新精簡）"
            elif not multiple:
                label += "（生成最終摘要）"
            report(position, label)
            instruction = (
                system
                + "\n保留來源編號、人名、條件、數字、公式、例子與例外，不推測資料以外的內容。"
            )
            if multiple:
                target = max(80, min(450, len(chunk.encode()) // (10 if retry else 6)))
                instruction += f"本輪限 {target} 字以內，僅整理所附部分，保留需求指定的具體細節與對應編號，供下一輪整合。最終格式留待最後一輪。"
                if retry:
                    instruction += "上次結果過長，請刪除引言與重複敘述，只回傳高資訊量條列。"
            payload = {
                "model": model,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": ctx,
                    "num_predict": 1536 if multiple else 3072,
                },
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": f"主題 {topic}\n{chunk}"},
                ],
            }

            available = ctx - len((instruction + topic + chunk).encode()) - 128

            def generate(payload=payload, label=label, available=available):
                for limit in (payload["options"]["num_predict"], 4096):
                    if ctx == 4096:
                        limit = min(limit, available)
                    payload = {
                        **payload,
                        "options": {**payload["options"], "num_predict": limit},
                    }
                    data = chat(address, payload, 300).json()
                    answer = (data.get("message", {}).get("content") or "").strip()
                    if answer and data.get("done_reason") != "length":
                        break
                else:
                    raise ValueError(f"{label} 回應空白或被截斷。請改用支援較長內容的模型。")
                return answer

            with step(label):
                results.append(resume(f"{level}-{int(retry)}-{i}", generate))
        if not multiple:
            return results[0], detail
        if level == 1 and not detail:
            detail = results
        if sum(len(s.encode()) for s in results) >= sum(len(s.encode()) for s in groups) * 0.92:
            if not retry:
                retry = True
                continue
            raise ValueError("模型未能縮短中間筆記，請調整提示詞或更換模型。")
        retry = False
        groups = pack(results, budget)
        level += 1
