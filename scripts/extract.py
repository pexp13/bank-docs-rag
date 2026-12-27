"""Извлекает текст и таблицы из скачанных документов.

PDF: pdfplumber, постранично. Каждая строка таблицы дублируется с заголовками
столбцов, чтобы по ней можно было искать без просмотра картинки.
HTML: BeautifulSoup, только основной текст страницы.
Результат: data/extracted/pages.jsonl, data/extracted/docs.json,
data/extracted/docs/<id>.txt (для просмотра глазами).
"""
import json
import re
import sys
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "extracted"


def clean(s):
    if s is None:
        return ""
    s = s.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(s.split())


def render_table(rows):
    """Возвращает markdown-таблицу и список строк с заголовками столбцов."""
    rows = [[clean(c) for c in row] for row in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return "", []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    # одноколоночные рамки pdfplumber вокруг абзацев таблицами не считаем
    active = sum(1 for i in range(width) if any(r[i] for r in rows))
    cells = sum(1 for r in rows for c in r if c)
    if width < 2 or active < 2 or cells < 4:
        return "", []
    # заголовок: первая непустая строка; если в ней мало заполненных ячеек,
    # берем первые две строки (бывает двухэтажная шапка)
    header = rows[0]
    filled = sum(1 for c in header if c)
    start = 1
    if filled < width / 2 and len(rows) > 1:
        second = rows[1]
        header = [f"{a} / {b}".strip(" /") if a and b and a != b else (a or b)
                  for a, b in zip(header, second)]
        start = 2
    names = []
    seen = {}
    for i, h in enumerate(header):
        name = h or f"столбец {i + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({seen[name]})"
        names.append(name)
    md = ["| " + " | ".join(h.replace("|", "/") for h in header) + " |",
          "|" + "---|" * width]
    lines = []
    for r in rows[start:]:
        md.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")
        pairs = [f"{h}: {v}" for h, v in zip(names, r) if v]
        if pairs:
            lines.append("; ".join(pairs))
    if not lines:
        # таблица из одной шапки: сохраняем хотя бы ее
        lines = ["; ".join(f"{h}: {v}" for h, v in zip(names, header) if v)]
    return "\n".join(md), lines


def extract_pdf(path, doc_id, title):
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text(x_tolerance=1.5, y_tolerance=3) or ""
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            tables_md, table_lines = [], []
            try:
                found = page.find_tables()
                for t in found:
                    md, lines = render_table(t.extract())
                    if md:
                        tables_md.append(md)
                        table_lines.extend(lines)
            except Exception as e:  # битая таблица не должна ронять документ
                print(f"  таблица {doc_id} с.{i}: {e}", file=sys.stderr)
            tables_text = "\n".join(table_lines)
            pages.append({
                "doc_id": doc_id, "title": title, "page": i, "kind": "pdf",
                "text": text, "tables_text": tables_text,
                "tables_md": tables_md,
                "full": (text + ("\n\nТАБЛИЦЫ:\n" + tables_text if tables_text else "")).strip(),
            })
    return pages


def html_main(soup):
    for bad in soup(["script", "style", "noscript", "svg", "nav", "header",
                     "footer", "form", "button", "iframe"]):
        bad.decompose()
    best = None
    cc = soup.find(id="content-container")
    if cc is not None:
        bad_words = ("header", "footer", "cookie", "menu", "banner", "breadcrumb",
                     "modal", "popup", "share", "subscription", "subscribe")
        parts = []
        for ch in cc.find_all(recursive=False):
            cls = " ".join(ch.get("class", [])) + " " + (ch.get("id") or "")
            if any(w in cls.lower() for w in bad_words):
                continue
            parts.append(ch)
        if parts:
            best = soup.new_tag("div")
            for ch in parts:
                best.append(ch.extract())
    if best is None:
        cands = []
        for sel in ["main", "article", "[role=main]", "#content", ".content",
                    ".b-content", ".l-content", ".page-content", ".faq", ".b-faq",
                    ".content-block", "#main-content"]:
            cands.extend(soup.select(sel))
        best_score = 0
        for c in cands:
            txt = clean(c.get_text(" ", strip=True))
            links = clean(" ".join(a.get_text(" ", strip=True) for a in c.find_all("a")))
            score = len(txt) - 0.7 * len(links)
            if score > best_score:
                best, best_score = c, score
    if best is None or len(clean(best.get_text(" ", strip=True))) < 300:
        best = soup.body or soup
    # превращаем заголовки и абзацы в строки
    lines = []
    for el in best.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "tr", "div", "span", "td", "th", "summary"]):
        if el.find(["h1", "h2", "h3", "h4", "h5", "p", "li", "table"]):
            continue
        t = clean(el.get_text(" ", strip=True))
        if not t or t in lines[-1:]:
            continue
        tag = el.name
        if tag in ("h1", "h2", "h3", "h4", "h5"):
            t = ("#" * int(tag[1])) + " " + t
        lines.append(t)
    if not lines:
        lines = [clean(best.get_text("\n", strip=True))]
    # до заголовка h1 обычно идут только хлебные крошки
    for i, line in enumerate(lines):
        if line.startswith("# "):
            lines = lines[i:]
            break
    boiler = {"Ответ был полезен?", "Да", "Нет", "Другое", "Отправить",
              "Копировать ссылку", "Страница была полезной?",
              "Пожалуйста, расскажите, почему вам не подошел этот ответ?",
              "Ответ ссылается на неактуальные данные",
              "Ответ не помог решить проблему",
              "Спасибо, что помогаете нам стать лучше!"}
    out = []
    for line in lines:
        if line in boiler:
            continue
        if line.startswith("На сайте Банка России используются файлы cookie"):
            continue
        if line.startswith("Оставаясь на www.cbr.ru"):
            continue
        out.append(line)
    return "\n".join(out)


def extract_html(path, doc_id, title):
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    h1 = soup.find("h1")
    page_title = clean(h1.get_text(" ", strip=True)) if h1 else (title or "")
    text = html_main(soup)
    return [{
        "doc_id": doc_id, "title": page_title or title, "page": 1, "kind": "html",
        "text": text, "tables_text": "", "tables_md": [], "full": text,
    }]


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "docs").mkdir(exist_ok=True)
    meta = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    all_pages, docs = [], []
    for s in meta["sources"]:
        if only and s["id"] not in only:
            continue
        ext = "pdf" if s["kind"] == "pdf" else "html"
        path = DATA / ext / f"{s['id']}.{ext}"
        if not path.exists():
            print("нет файла, пропускаю", s["id"])
            continue
        try:
            if s["kind"] == "pdf":
                pages = extract_pdf(path, s["id"], s["title"])
            else:
                pages = extract_html(path, s["id"], s["title"])
        except Exception as e:
            print("ОШИБКА", s["id"], e)
            continue
        all_pages.extend(pages)
        dump = []
        for p in pages:
            dump.append(f"=== стр. {p['page']} ===\n{p['full']}")
        (OUT / "docs" / f"{s['id']}.txt").write_text("\n\n".join(dump), encoding="utf-8")
        chars = sum(len(p["full"]) for p in pages)
        ntables = sum(len(p["tables_md"]) for p in pages)
        docs.append({"doc_id": s["id"], "title": pages[0]["title"] or s["title"],
                     "kind": s["kind"], "category": s.get("category"),
                     "pages": len(pages), "chars": chars, "tables": ntables,
                     "url": s["url"], "date": s.get("date")})
        print(f"{s['id']}: {len(pages)} стр., {chars} знаков, таблиц {ntables}")
    (OUT / "pages.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in all_pages) + "\n", encoding="utf-8")
    (OUT / "docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print("всего документов", len(docs), "страниц", len(all_pages))


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
