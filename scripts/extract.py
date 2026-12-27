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


def cell_text(page, cell):
    try:
        return clean(page.crop(cell).extract_text() or "")
    except Exception:
        return ""


def render_table(page, table):
    """Возвращает markdown-таблицу и строки «заголовок: значение».

    pdfplumber отдает объединенные ячейки как None, поэтому границы листовых
    столбцов берем по самой подробной строке, а шапку собираем по строкам выше
    первого пронумерованного пункта. Значение из широкой ячейки достается всем
    столбцам, которые она накрывает.
    """
    rows = table.rows
    if not rows:
        return "", []
    texts = [[None if c is None else cell_text(page, c) for c in r.cells] for r in rows]
    best = max(range(len(rows)), key=lambda i: sum(1 for t in texts[i] if t))
    leaf = [(c[0], c[2]) for c in rows[best].cells if c is not None]
    width = len(leaf)
    if width < 2:
        return "", []

    first_data = None
    for i, r in enumerate(rows):
        first = texts[i][0] or ""
        vals = [t for t in texts[i][1:] if t]
        if vals and re.match(r"^\s*(?:\d+[\.\)]|[\u2022\-]|[a-zа-я][\.\)])", first):
            first_data = i
            break
    if first_data is None:
        header_idx = [0] if len(rows) > 1 and any(texts[0][1:]) else []
        data_start = 1 if header_idx else 0
    else:
        data_start = first_data
        top = rows[first_data].bbox[1]
        header_idx = [i for i in range(first_data)
                      if rows[i].bbox[1] < top - 0.5 and any(texts[i])]

    def cover(cell):
        return [k for k, (x0, x1) in enumerate(leaf)
                if cell[0] < x1 - 1 and cell[2] > x0 + 1]

    if not header_idx:
        labels = ["Условие", "Тариф"] + [f"столбец {k + 1}" for k in range(2, width)]
    else:
        labels = []
        for k, (x0, x1) in enumerate(leaf):
            parts = []
            for i in header_idx:
                for c, t in zip(rows[i].cells, texts[i]):
                    if c is None or not t:
                        continue
                    if c[0] < x1 - 1 and c[2] > x0 + 1 and t not in parts:
                        parts.append(t)
            labels.append(" / ".join(parts) or ("Условие" if k == 0 else f"столбец {k + 1}"))
        # две колонки с одинаковой шапкой различаем по строке «Тип ...»
        if len(set(labels)) < len(labels):
            for i in range(data_start, len(rows)):
                first = texts[i][0] or ""
                if re.match(r"^\s*\d+[\.\)]", first) and re.search(r"тип|название", first, re.I):
                    for k in range(1, width):
                        val = texts[i][k] if k < len(texts[i]) else None
                        if val and val not in labels[k]:
                            labels[k] = f"{labels[k]} / {val}"
                    break
        seen = {}
        for k, lab in enumerate(labels):
            seen[lab] = seen.get(lab, 0) + 1
            if seen[lab] > 1:
                labels[k] = f"{lab} ({seen[lab]})"

    md_rows = []
    lines = []
    for i in range(data_start, len(rows)):
        if i in header_idx:
            continue
        row_cells = [""] * width
        pairs = []
        for c, t in zip(rows[i].cells, texts[i]):
            if c is None or not t:
                continue
            cols = cover(c)
            if not cols:
                continue
            row_cells[cols[0]] = t
            name = " / ".join(dict.fromkeys(labels[k] for k in cols))
            pairs.append(f"{name}: {t}")
        if not any(row_cells):
            continue
        md_rows.append("| " + " | ".join(v.replace("|", "/") for v in row_cells) + " |")
        if pairs:
            lines.append("; ".join(pairs))
    if not lines and not md_rows:
        return "", []
    md = "\n".join(
        ["| " + " | ".join(l.replace("|", "/") for l in labels) + " |",
         "|" + "---|" * width] + md_rows)
    return md, lines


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
                    md, lines = render_table(page, t)
                    if md:
                        tables_md.append(md)
                        table_lines.extend(lines)
            except Exception as e:  # битая таблица не должна ронять документ
                print(f"  таблица {doc_id} с.{i}: {e}", file=sys.stderr)
            tables_text = "\n".join(table_lines)
            extra = ""
            if tables_md:
                extra += "\n\nТАБЛИЦЫ:\n" + "\n\n".join(tables_md)
            if tables_text:
                extra += "\n\nСТРОКИ ТАБЛИЦ:\n" + tables_text
            pages.append({
                "doc_id": doc_id, "title": title, "page": i, "kind": "pdf",
                "text": text, "tables_text": tables_text,
                "tables_md": tables_md,
                "full": (text + extra).strip(),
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
    # обходим блоки сверху вниз: контейнер с вложенными блоками не дублируем
    lines = []
    block_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "ul", "ol", "table",
                  "tr", "td", "th", "div", "section", "article", "summary", "dt", "dd"}

    def walk(el):
        children = [c for c in el.children if getattr(c, "name", None)]
        if any(c.name in block_tags for c in children):
            for c in children:
                walk(c)
            return
        t = clean(el.get_text(" ", strip=True))
        if not t:
            return
        if len(el.name) == 2 and el.name[0] == "h" and el.name[1].isdigit():
            t = ("#" * int(el.name[1])) + " " + t
        if not lines or t != lines[-1]:
            lines.append(t)

    walk(best)
    if not lines:
        lines = [clean(best.get_text("\n", strip=True))]
    # до заголовка h1 обычно идут только хлебные крошки
    for i, line in enumerate(lines):
        if line.startswith("# "):
            lines = lines[i:]
            break
    boiler_sub = (
        "Ответ был полезен", "Пожалуйста, расскажите", "Ответ ссылается на",
        "Ответ не помог", "Спасибо, что помогаете", "Эта страница полезна",
        "клиентов считают страницу полезной", "Страница была полезной",
        "Последнее обновление страницы", "На сайте Банка России используются файлы cookie",
        "Оставаясь на www.cbr.ru", "Копировать ссылку", "Обновлено:",
    )
    boiler_exact = {"Да", "Нет", "Другое", "Отправить"}
    out = []
    for line in lines:
        if line in boiler_exact or any(s in line for s in boiler_sub):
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
