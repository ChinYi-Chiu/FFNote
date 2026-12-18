async (stage, whisper, whisperHost, model, ollamaHost, script, correct, summarize,
       translate, target, detect, mode, preset, threads, cpu, resourceMode, cap,
       reserve, ram, shared, lines, collect, folder, combine, preload) => {
  const batch = __BATCH__;
  const stages = __STAGES__;
  const step = batch ? "auto" : stage;
  const transcribe = ["auto", "whisper", "full"].includes(step);
  const correcting = (transcribe && correct || ["correct", "correct_only"].includes(step))
    && !["英文", "日文"].includes(script);
  const writing = ["summary", "integrate"].includes(step) || (summarize && !["translation", "correct_only"].includes(step));
  const translating = step === "translation" || (translate && !["summary", "integrate", "correct_only"].includes(step));
  const actions = [];
  if (transcribe && detect) actions.push("講者辨識");
  if (correcting) actions.push("校正");
  if (writing) actions.push("筆記（" + (mode === "進階版" ? "自訂需求" : preset) + "）");
  if (translating) actions.push("翻譯成" + target);
  const count = new Set((lines || "").split(/\r?\n/).map(s => s.trim().replace(/^"+|"+$/g, "")).filter(Boolean)).size;
  const locationLabel = host => {
    if (!host?.trim()) return "本機";
    try {
      const url = new URL(host.includes("://") ? host : "http://" + host);
      return url.host;
    } catch { return "自訂位址"; }
  };
  const legacy = resourceMode === "沿用舊版";
  const rows = [
    ["執行起點", batch ? "系列批次 · " + count + " 部" : stages[step]],
    ["逐字稿", transcribe ? script + " · " + whisper + " · " + locationLabel(whisperHost) : "沿用現有逐字稿"],
    ["處理項目", actions.join("、") || "僅轉錄"],
  ];
  if (correcting || writing || translating) {
    rows.push(["Ollama", (model || "未選模型") + " · " + locationLabel(ollamaHost)]);
  }
  if (batch) {
    const extras = [];
    if (collect) extras.push("收藏至「" + (folder || "根目錄") + "」");
    if (combine) extras.push("系列總筆記");
    if (preload && resourceMode !== "背景模式" && !cpu && !threads) extras.push("資源足夠時預下載");
    if (extras.length) rows.push(["批次選項", extras.join("、")]);
  }
  rows.push(["資源管理", resourceMode + (cpu ? " · 本機僅 CPU" : "") +
    " · 執行緒 " + (threads || "自動")]);
  if (!legacy) {
    rows.push(["資源預算", "顯存 " + (cap ? cap + " MiB" : "自動") +
      "，保留顯存 " + reserve + " MiB、RAM " + ram + " MiB"]);
    if (shared) rows.push(["遠端資源", "Whisper 與 Ollama 共用主機"]);
  }

  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-labelledby", "ffnote-confirm-title");
  dialog.style.cssText = "width:min(510px,92vw);max-height:88dvh;overflow:auto;margin:auto;padding:22px;border:1px solid var(--border-color-primary,#888);border-radius:16px;background:var(--block-background-fill,Canvas);color:var(--body-text-color,CanvasText);box-shadow:0 20px 80px #0005;font:15px/1.6 system-ui";
  const add = (parent, tag, text, css) => {
    const el = document.createElement(tag);
    el.textContent = text;
    el.style.cssText = css;
    parent.append(el);
    return el;
  };
  add(dialog, "h2", "確認執行設定", "font-size:20px;font-weight:700;margin:0 0 14px").id = "ffnote-confirm-title";
  const grid = add(dialog, "div", "", "display:grid;grid-template-columns:auto 1fr;gap:7px 14px");
  for (const [label, value] of rows) {
    add(grid, "span", label, "opacity:.75");
    add(grid, "span", value, "overflow-wrap:anywhere");
  }
  const risk = add(dialog, "div", "", "background:#f59e0b1c;padding:12px;border-radius:10px;margin:16px 0");
  add(risk, "strong", "⚠ 硬體效能風險警告", "font-weight:700");
  const advice = legacy ? "舊版模式會略過用量檢查，建議改用自動平衡。"
    : cpu ? "本機僅用 CPU 可能較慢，並增加 RAM 用量。"
    : "顯存預算是估算值，請保留其他程式需要的空間。";
  add(risk, "div", "記憶體或顯存不足時，電腦可能變慢，工作也可能中斷。" + advice, "margin-top:4px");
  const buttons = add(dialog, "div", "", "display:flex;justify-content:flex-end;gap:10px");
  const style = "border-radius:9px;padding:9px 16px;cursor:pointer;font-weight:600;";
  const cancel = add(buttons, "button", "取消並修改", style + "border:1px solid #8888;background:transparent;color:inherit");
  const confirm = add(buttons, "button", "確認執行", style + "border:0;background:#bd4908;color:white");
  document.body.append(dialog);
  return new Promise(resolve => {
    cancel.onclick = () => dialog.close();
    confirm.onclick = () => dialog.close("start");
    dialog.onclose = () => {
      dialog.remove();
      resolve(dialog.returnValue === "start" ? String(performance.now()) : {__type__: "update"});
    };
    dialog.showModal();
  });
}
