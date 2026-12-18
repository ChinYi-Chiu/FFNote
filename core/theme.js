() => {
  const key = "ffnote.theme.v1";
  const select = document.querySelector("#ffnote-theme");
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const url = new URL(location.href);
  const valid = value => ["dark", "light", "system"].includes(value);
  let choice = "system";
  try {
    const saved = localStorage.getItem(key);
    if (valid(saved)) choice = saved;
  } catch {}
  function apply() {
    const dark = choice === "dark" || (choice === "system" && system.matches);
    document.body.classList.toggle("dark", dark);
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    if (select) select.value = choice;
  }
  function save(value) {
    choice = value;
    try { localStorage.setItem(key, choice); } catch {}
    apply();
  }
  const requested = url.searchParams.get("__theme");
  if (valid(requested)) {
    save(requested);
    url.searchParams.delete("__theme");
    history.replaceState(history.state, "", url);
  } else {
    apply();
  }
  if (select) select.onchange = () => save(select.value);
  system.addEventListener("change", apply);
  window.addEventListener("storage", event => {
    if (event.key === key) {
      choice = valid(event.newValue) ? event.newValue : "system";
      apply();
    }
  });
}
