"""Собирает самодостаточную страницу reports/review.html для ручной проверки вопросов."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QF = ROOT / "questions/questions.jsonl"
OUT = ROOT / "reports/review.html"

QUESTIONS = [json.loads(l) for l in QF.read_text(encoding="utf-8").splitlines() if l.strip()]
# сначала тест, потом остальное (dev)
QUESTIONS.sort(key=lambda q: (0 if q.get("split") == "test" else 1, int(q["id"][1:])))
meta = {
    "answerable": sum(1 for q in QUESTIONS if q["kind"] == "answerable"),
    "unanswerable": sum(1 for q in QUESTIONS if q["kind"] == "unanswerable"),
    "dev": sum(1 for q in QUESTIONS if q.get("split") == "dev"),
    "test": sum(1 for q in QUESTIONS if q.get("split") == "test"),
    "test_answerable": sum(1 for q in QUESTIONS if q.get("split") == "test" and q["kind"] == "answerable"),
    "test_unanswerable": sum(1 for q in QUESTIONS if q.get("split") == "test" and q["kind"] == "unanswerable"),
    "dev_answerable": sum(1 for q in QUESTIONS if q.get("split") == "dev" and q["kind"] == "answerable"),
    "dev_unanswerable": sum(1 for q in QUESTIONS if q.get("split") == "dev" and q["kind"] == "unanswerable"),
}

TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Черновик: проверка вопросов RAG</title>
<style>
  :root { --bg:#f5f6f8; --card:#fff; --line:#d9dde3; --muted:#667085; --ok:#157347; --fix:#b26a00; --drop:#b42318; --accent:#1f5fa8; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 "Segoe UI", Arial, sans-serif; background:var(--bg); color:#1d2433; }
  header { position:sticky; top:0; z-index:5; background:#fff; border-bottom:1px solid var(--line); padding:12px 20px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
  header h1 { font-size:18px; margin:0 12px 0 0; }
  .badge { background:#fff3cd; color:#664d03; border:1px solid #ffe69c; border-radius:999px; padding:2px 10px; font-size:13px; }
  .stats { color:var(--muted); font-size:13px; }
  .wrap { max-width:1050px; margin:18px auto 60px; padding:0 16px; }
  .tabs { display:flex; gap:8px; margin:0 0 14px; flex-wrap:wrap; }
  .tabs button, .toolbar button { cursor:pointer; border:1px solid var(--line); background:#fff; border-radius:8px; padding:7px 12px; font:inherit; }
  .tabs button.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .toolbar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
  .toolbar input { padding:7px 10px; border:1px solid var(--line); border-radius:8px; min-width:240px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:14px; }
  .card.done { border-left:5px solid var(--ok); }
  .card.fix { border-left:5px solid var(--fix); }
  .card.drop { border-left:5px solid var(--drop); }
  .top { display:flex; justify-content:space-between; gap:10px; color:var(--muted); font-size:13px; margin-bottom:6px; flex-wrap:wrap; }
  .q { font-weight:600; font-size:17px; margin:4px 0 10px; }
  .row { margin:6px 0; }
  .label { color:var(--muted); font-size:13px; display:block; }
  .answer { background:#eef6ff; border-radius:8px; padding:8px 10px; }
  .quote { background:#f8f9fb; border-left:3px solid var(--line); padding:8px 10px; white-space:pre-wrap; }
  .src { color:var(--muted); font-size:13px; }
  .noanswer { color:var(--drop); font-weight:600; }
  .actions { display:flex; gap:8px; margin:12px 0 6px; flex-wrap:wrap; }
  .actions button { cursor:pointer; border:1px solid var(--line); background:#fff; border-radius:8px; padding:6px 12px; font:inherit; }
  .actions button[data-s="верно"].active { background:var(--ok); color:#fff; border-color:var(--ok); }
  .actions button[data-s="исправить"].active { background:var(--fix); color:#fff; border-color:var(--fix); }
  .actions button[data-s="выбросить"].active { background:var(--drop); color:#fff; border-color:var(--drop); }
  textarea { width:100%; min-height:58px; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font:inherit; resize:vertical; }
  .hint { color:var(--muted); font-size:12px; margin-top:4px; }
  .hidden { display:none; }
  code { background:#f1f3f5; padding:1px 5px; border-radius:5px; font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>Проверка вопросов для RAG</h1>
  <span class="badge">Черновик, проверка не завершена</span>
  <span class="stats" id="stats"></span>
</header>
<div class="wrap">
  <div class="toolbar">
    <button id="export">Скачать CSV</button>
    <button id="clear">Сбросить оценки</button>
    <input id="search" placeholder="Поиск по вопросу, цитате, документу">
    <span class="stats">Оценки и заметки хранятся в этом браузере (localStorage).</span>
  </div>
  <div class="tabs" id="tabs">
    <button data-tab="test" class="active">Тест (__NT__)</button>
    <button data-tab="dev">Остальное, dev (__ND__)</button>
    <button data-tab="all">Все, тест сначала (__N__)</button>
    <button data-tab="answerable">С ответом (__NA__)</button>
    <button data-tab="unanswerable">Без ответа (__NU__)</button>
    <button data-tab="todo">Без оценки (<span id="todo-n"></span>)</button>
  </div>
  <div id="list"></div>
</div>
<script>
const QUESTIONS = __DATA__;
const META = __META__;
const KEY = "bank-docs-rag-review-v2";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
let tab = "test";
let search = "";

function save() { localStorage.setItem(KEY, JSON.stringify(state)); }
function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c])); }
function statusOf(id) { return (state[id] && state[id].status) || ""; }
function noteOf(id) { return (state[id] && state[id].note) || ""; }

function cardHtml(q) {
  const s = statusOf(q.id);
  const ans = q.kind === "answerable"
    ? `<div class="row"><span class="label">Короткий ответ</span><div class="answer">${esc(q.answer)}</div></div>
       <div class="row"><span class="label">Цитата из документа</span><div class="quote">${esc(q.quote)}</div></div>
       <div class="row src">Документ: ${esc(q.doc_title || q.doc_id)} <code>${esc(q.doc_id)}</code></div>
       ${q.also_doc_ids ? `<div class="row src">Та же цитата засчитывается в: <code>${esc(q.also_doc_ids.join(", "))}</code></div>` : ""}
       <div class="row src">Страница: <b>${esc(q.page)}</b></div>`
    : `<div class="row noanswer">Ответа в корпусе нет</div>`;
  const cls = s === "верно" ? "done" : s === "исправить" ? "fix" : s === "выбросить" ? "drop" : "";
  const part = q.split === "test" ? "тест" : "dev";
  return `<div class="card ${cls}" data-id="${esc(q.id)}" data-kind="${esc(q.kind)}">
    <div class="top"><span>${esc(q.id)} · ${part} · ${q.kind === "answerable" ? "с ответом" : "без ответа"} · пункт: ${esc(q.unit_id || q.topic || "")}</span><span class="st">${s ? "оценка: " + esc(s) : "не оценено"}</span></div>
    <div class="q">${esc(q.question)}</div>
    ${ans}
    <div class="actions">
      <button data-s="верно" class="${s === "верно" ? "active" : ""}">верно</button>
      <button data-s="исправить" class="${s === "исправить" ? "active" : ""}">исправить</button>
      <button data-s="выбросить" class="${s === "выбросить" ? "active" : ""}">выбросить</button>
    </div>
    <span class="label">Заметка</span>
    <textarea placeholder="Что не так или как поправить">${esc(noteOf(q.id))}</textarea>
    <div class="hint">id: <code>${esc(q.id)}</code></div>
  </div>`;
}

function render() {
  const list = document.getElementById("list");
  const items = QUESTIONS.filter(q => {
    if (tab === "test" && q.split !== "test") return false;
    if (tab === "dev" && q.split !== "dev") return false;
    if (tab === "answerable" && q.kind !== "answerable") return false;
    if (tab === "unanswerable" && q.kind !== "unanswerable") return false;
    if (tab === "todo" && statusOf(q.id)) return false;
    if (search) {
      const hay = [q.id, q.question, q.answer, q.quote, q.doc_title, q.doc_id, q.unit_id].join(" ").toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });
  list.innerHTML = items.length ? items.map(cardHtml).join("") : "<p>Ничего не найдено.</p>";
  const done = QUESTIONS.filter(q => statusOf(q.id)).length;
  const counts = {верно: 0, "исправить": 0, "выбросить": 0};
  QUESTIONS.forEach(q => { const s = statusOf(q.id); if (s in counts) counts[s]++; });
  document.getElementById("stats").textContent = `всего ${QUESTIONS.length}: с ответом ${META.answerable}, без ответа ${META.unanswerable}; оценено ${done}: верно ${counts["верно"]}, исправить ${counts["исправить"]}, выбросить ${counts["выбросить"]}`;
  document.getElementById("todo-n").textContent = QUESTIONS.length - done;
  list.querySelectorAll(".card").forEach(card => {
    const id = card.dataset.id;
    card.querySelectorAll(".actions button").forEach(btn => {
      btn.addEventListener("click", () => {
        const s = btn.dataset.s;
        const cur = statusOf(id);
        state[id] = state[id] || {};
        state[id].status = cur === s ? "" : s;
        if (!state[id].status) delete state[id].status;
        save();
        render();
      });
    });
    const ta = card.querySelector("textarea");
    ta.addEventListener("input", () => {
      state[id] = state[id] || {};
      state[id].note = ta.value;
      save();
    });
  });
}

function csvCell(v) { return '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"'; }
document.getElementById("export").addEventListener("click", () => {
  const cols = ["id", "kind", "split", "question", "answer", "doc_id", "doc_title", "page", "quote", "unit_id", "status", "note"];
  const rows = [cols.join(";")].concat(QUESTIONS.map(q => cols.map(c => csvCell(c === "status" ? statusOf(q.id) : c === "note" ? noteOf(q.id) : q[c])).join(";")));
  const blob = new Blob(["\ufeff" + rows.join("\r\n")], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "questions_review.csv";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
document.getElementById("clear").addEventListener("click", () => {
  if (!confirm("Удалить все оценки и заметки в этом браузере?")) return;
  state = {}; save(); render();
});
document.getElementById("tabs").addEventListener("click", e => {
  const b = e.target.closest("button[data-tab]");
  if (!b) return;
  tab = b.dataset.tab;
  document.querySelectorAll("#tabs button").forEach(x => x.classList.toggle("active", x === b));
  render();
});
document.getElementById("search").addEventListener("input", e => { search = e.target.value.trim().toLowerCase(); render(); });
render();
</script>
</body>
</html>
"""


def main():
    data = json.dumps(QUESTIONS, ensure_ascii=False).replace("<", "\\u003c")
    page = (TEMPLATE.replace("__DATA__", data).replace("__META__", json.dumps(meta))
            .replace("__N__", str(len(QUESTIONS)))
            .replace("__NT__", str(meta["test"]))
            .replace("__ND__", str(meta["dev"]))
            .replace("__NA__", str(meta["answerable"]))
            .replace("__NU__", str(meta["unanswerable"])))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(OUT, len(page), "байт, вопросов", len(QUESTIONS), meta)


if __name__ == "__main__":
    main()
