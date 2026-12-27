"""Две нарезки корпуса: по пунктам/разделам и фиксированная по токенам."""
import bisect
import re
from collections import defaultdict

from transformers import AutoTokenizer

from .text import norm_ws

CLAUSE_RE = re.compile(r"(?m)^[ \t]*(\d{1,2}(?:\.\d{1,3}){0,4})\.[ \t]+(?=\S)")
FIXED_TARGET = 400
FIXED_OVERLAP = 80
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
PAGE_FOOTER_RE = re.compile(r"^(Страница\s+\d+\s+из\s+\d+|\d{1,3}|_{5,})$")
SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[А-ЯA-Z«(])")


def clean_pdf_text(text, title):
    head = norm_ws(title)[:45].lower()
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if PAGE_FOOTER_RE.match(s):
            continue
        low = s.lower()
        if head and len(low) > 30 and low.startswith(head) and "райффайзенбанк" in low:
            continue
        if set(s) <= {"_", "-", " "}:
            continue
        out.append(s)
    return "\n".join(out)


def split_sentences(text, max_chars=1500):
    """Режет длинный кусок по предложениям, не превышая max_chars по возможности."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    parts, cur = [], ""
    for sent in SENT_SPLIT.split(text):
        if cur and len(cur) + len(sent) + 1 > max_chars:
            parts.append(cur.strip())
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        parts.append(cur.strip())
    # совсем без знаков препинания: режем по словам
    result = []
    for p in parts:
        while len(p) > max_chars * 1.4:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            result.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            result.append(p)
    return result


class PageMap:
    """Перевод позиции в общем тексте документа в номер страницы."""

    def __init__(self, pages, field="full"):
        self.starts, self.ends, self.nums = [], [], []
        pos = 0
        parts = []
        for p in pages:
            t = p.get(field) or ""
            parts.append(t)
            self.starts.append(pos)
            self.ends.append(pos + len(t))
            self.nums.append(p["page"])
            pos += len(t) + 2
        self.text = "\n\n".join(parts)

    def page_at(self, pos):
        i = bisect.bisect_right(self.starts, pos) - 1
        i = max(0, min(i, len(self.nums) - 1))
        return self.nums[i]

    def page_range(self, start, end):
        return self.page_at(start), self.page_at(max(start, end - 1))


def chunks_from_html(doc_id, title, pages):
    text = pages[0].get("text") or ""
    lines = [l.rstrip() for l in text.splitlines()]
    h1 = ""
    for l in lines:
        m = HEADING_RE.match(l.strip())
        if m and len(m.group(1)) == 1:
            h1 = m.group(2).strip()
            break
    doc_title = h1 or title
    chunks = []
    section = doc_title
    buf = []

    def flush(item=None):
        nonlocal buf
        body = "\n".join(x for x in buf if x.strip()).strip()
        buf = []
        if len(body) < 30:
            return
        for part in split_sentences(body, 1600):
            if len(part) >= 30:
                chunks.append({"doc_id": doc_id, "title": doc_title,
                               "item": (item or section).strip(), "page_start": 1,
                               "page_end": 1, "text": part})

    in_qa = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = HEADING_RE.match(line)
        if m:
            flush()
            in_qa = False
            lvl, head = len(m.group(1)), m.group(2).strip()
            if lvl == 1:
                continue
            section = head
            buf = [line]
            continue
        # вопрос отдельной строкой начинает новый кусок (FAQ, база знаний, ЦБ)
        if line.endswith("?") and len(line) <= 220:
            if in_qa or buf:
                flush(item=buf[0].strip() if in_qa and buf else None)
            buf = [line]
            in_qa = True
            continue
        buf.append(line)
    flush(item=buf[0].strip() if in_qa and buf else None)
    return chunks


def chunks_from_pdf_struct(doc_id, title, pages):
    pm = PageMap(pages, "full")
    raw_pages = PageMap(pages, "text")
    chunks = []
    # пункты берем из сырого текста страниц, без приписанных таблиц
    raw = raw_pages.text
    matches = list(CLAUSE_RE.finditer(raw))
    if len(matches) >= 2:
        # шапка и текст до первого пункта тоже нужны (даты, ставки, условия открытия)
        if matches[0].start() > 0:
            body = clean_pdf_text(raw[:matches[0].start()], title)
            if len(body) >= 30:
                ps, pe = raw_pages.page_range(0, matches[0].start())
                for part in split_sentences(body, 1700):
                    if len(part) >= 30:
                        chunks.append({"doc_id": doc_id, "title": title, "item": "преамбула",
                                       "page_start": ps, "page_end": pe, "text": part})
        for k, m in enumerate(matches):
            start = m.start()
            end = matches[k + 1].start() if k + 1 < len(matches) else len(raw)
            item = m.group(1)
            body = clean_pdf_text(raw[start:end], title)
            if len(body) < 40:
                continue
            ps, pe = raw_pages.page_range(start, end)
            for part in split_sentences(body, 1700):
                if len(part) >= 40:
                    chunks.append({"doc_id": doc_id, "title": title, "item": item,
                                   "page_start": ps, "page_end": pe, "text": part})
    else:
        # нет нумерации: страницы и разделы
        for p in pages:
            body = clean_pdf_text(p.get("text") or "", title)
            if len(body) < 40:
                continue
            first = body.splitlines()[0][:90]
            item = first if len(first) < 90 else f"стр. {p['page']}"
            for part in split_sentences(body, 1700):
                if len(part) >= 40:
                    chunks.append({"doc_id": doc_id, "title": title, "item": item,
                                   "page_start": p["page"], "page_end": p["page"],
                                   "text": part})
    # таблицы: строки с заголовками столбцов, отдельными кусками по странице
    for p in pages:
        tlines = [l for l in (p.get("tables_text") or "").splitlines() if l.strip()]
        if not tlines:
            continue
        pieces = []
        for l in tlines:
            pieces.extend(split_sentences(l, 1400) if len(l) > 1400 else [l])
        group, size = [], 0
        groups = []
        for l in pieces:
            if group and size + len(l) > 1500:
                groups.append(group)
                group, size = [], 0
            group.append(l)
            size += len(l)
        if group:
            groups.append(group)
        for g in groups:
            chunks.append({"doc_id": doc_id, "title": title,
                           "item": f"таблица, стр. {p['page']}",
                           "page_start": p["page"], "page_end": p["page"],
                           "text": "\n".join(g)})
    return chunks


def structural_chunks(pages_by_doc, docs_meta):
    out = []
    for doc_id, pages in pages_by_doc.items():
        meta = docs_meta[doc_id]
        title = meta["title"]
        kind = meta["kind"]
        if kind == "html":
            chunks = chunks_from_html(doc_id, title, pages)
        else:
            chunks = chunks_from_pdf_struct(doc_id, title, pages)
        for c in chunks:
            c["method"] = "structural"
        out.extend(chunks)
    return add_ids(out)


def _tokenize_with_offsets(tokenizer, text):
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=False, verbose=False)
    return enc["offset_mapping"]


def _nearest_item(pos, spans, default):
    best = default
    for start, end, item in spans:
        if start <= pos:
            best = item
        else:
            break
    return best


def fixed_chunks(pages_by_doc, docs_meta, tokenizer_name="intfloat/multilingual-e5-small",
                 target=FIXED_TARGET, overlap=FIXED_OVERLAP):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    step = target - overlap
    out = []
    for doc_id, pages in pages_by_doc.items():
        meta = docs_meta[doc_id]
        title = meta["title"]
        pm = PageMap(pages, "full")
        text = pm.text
        if not text.strip():
            continue
        offsets = _tokenize_with_offsets(tokenizer, text)
        offsets = [(a, b) for a, b in offsets if b > a]
        if not offsets:
            continue
        # пункты или заголовки, чтобы указать место в документе
        spans = []
        lines = text.splitlines(keepends=True)
        pos = 0
        for line in lines:
            s = line.strip()
            m = CLAUSE_RE.match(s) if meta["kind"] == "pdf" else HEADING_RE.match(s)
            if m:
                item = m.group(1) if meta["kind"] == "pdf" else f"{'#' * len(m.group(1))} {m.group(2)}"
                spans.append((pos, pos + len(line), item))
            pos += len(line)
        spans.sort()
        n = len(offsets)
        starts = range(0, n, step)
        for i in starts:
            j = min(i + target, n)
            if j - i < 80 and i > 0:
                break
            cstart = offsets[i][0]
            cend = offsets[j - 1][1]
            body = text[cstart:cend].strip()
            if len(body) < 80:
                continue
            ps, pe = pm.page_range(cstart, cend)
            item = _nearest_item(cstart, spans, title)
            out.append({"doc_id": doc_id, "title": title, "item": item,
                        "page_start": ps, "page_end": pe, "text": body,
                        "n_tokens": j - i})
            if j == n:
                break
    for c in out:
        c["method"] = "fixed"
    return add_ids(out)


def add_ids(chunks):
    counts = defaultdict(int)
    for c in chunks:
        k = c["doc_id"]
        counts[k] += 1
        c["chunk_id"] = f"{c['method'][:4]}_{k}_{counts[k]:04d}"
    return chunks
