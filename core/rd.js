() => {
  if (window.ffnoteError) return;
  const enabled = () => {
    try { return localStorage.getItem("ffnote.rd.errors") === "1"; }
    catch { return false; }
  };
  const dialog = document.createElement("dialog");
  dialog.setAttribute("aria-label", "FFNote RD 錯誤紀錄");
  dialog.style.cssText = "width:min(580px,92vw);max-height:80vh;padding:20px;border:1px solid #b45309;border-radius:14px;background:#192328;color:#fff";
  const heading = document.createElement("strong");
  heading.textContent = "FFNote RD · 錯誤與警告";
  const log = document.createElement("pre");
  log.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;max-height:52vh;overflow:auto;color:white;margin:16px 0";
  const close = document.createElement("button");
  close.textContent = "取消";
  close.style.cssText = "background:white;color:#192328;border-radius:6px;padding:8px 20px;cursor:pointer";
  close.onclick = () => { dialog.close(); log.textContent = ""; };
  dialog.oncancel = e => e.preventDefault();
  dialog.append(heading, log, close);
  document.body.append(dialog);
  window.ffnoteError = message => {
    if (!enabled() || !message) return;
    log.textContent += new Date().toLocaleTimeString() + "  " + message + "\n\n";
    if (!dialog.open) dialog.showModal();
  };
  window.addEventListener("error", e => window.ffnoteError(e.message));
  window.addEventListener("unhandledrejection", e => window.ffnoteError(e.reason?.message || String(e.reason)));
  const seen = new WeakSet();
  const selector = ".toast-body.error, .toast-body.warning";
  new MutationObserver(records => {
    if (!enabled()) return;
    for (const record of records) for (const node of record.addedNodes) {
      if (node.nodeType !== 1) continue;
      const alerts = node.matches(selector) ? [node] : node.querySelectorAll(selector);
      for (const alert of alerts) {
        if (seen.has(alert)) continue;
        seen.add(alert);
        window.ffnoteError(alert.textContent.trim());
      }
    }
  }).observe(document.body, { childList: true, subtree: true });
}
