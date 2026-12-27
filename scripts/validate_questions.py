"""Проверяет разметку вопросов: цитата есть на странице, поля на месте.

Заодно находит пункт документа по структурной нарезке и раскладывает вопросы
на dev/test целыми пунктами, чтобы вопросы одного пункта не попали в обе части.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.text import canon, norm_ws

QDIR = ROOT / "questions"
QFILE = QDIR / "questions.jsonl"


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path, rows):
    Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                          encoding="utf-8")


def assign_splits(rows, seed=42):
    """Группы (unit_id) целиком уходят в dev или test, примерно 70/30."""
    rng = random.Random(seed)
    for kind in ("answerable", "unanswerable"):
        pool = [r for r in rows if r["kind"] == kind]
        groups = defaultdict(list)
        for r in pool:
            groups[r.get("unit_id") or f"unans::{r.get('topic', r['id'])}"].append(r)
        units = list(groups)
        rng.shuffle(units)
        units.sort(key=lambda u: -len(groups[u]))
        target_dev = round(0.7 * len(pool))
        dev_n = 0
        for u in units:
            size = len(groups[u])
            if dev_n + size <= target_dev + 2 or dev_n == 0:
                for r in groups[u]:
                    r["split"] = "dev"
                dev_n += size
            else:
                for r in groups[u]:
                    r["split"] = "test"
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(QFILE))
    ap.add_argument("--split", action="store_true", help="разложить по dev/test и сохранить")
    ap.add_argument("--save", action="store_true", help="сохранить unit_id и doc_title, не меняя split")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    qpath = Path(args.file)
    rows = load_jsonl(qpath)
    pages = defaultdict(list)
    for p in load_jsonl(ROOT / "data/extracted/pages.jsonl"):
        pages[p["doc_id"]].append(p)
    docs = {d["doc_id"]: d for d in json.loads((ROOT / "data/extracted/docs.json").read_text(encoding="utf-8"))}
    schunks = load_jsonl(ROOT / "data/chunks/structural.jsonl")
    chunks_by_doc = defaultdict(list)
    for c in schunks:
        chunks_by_doc[c["doc_id"]].append(c)

    errors, warnings = [], []
    ids = set()
    for r in rows:
        rid = r.get("id")
        if not rid or rid in ids:
            errors.append(f"id пустой или повторяется: {rid}")
        ids.add(rid)
        if r.get("kind") == "unanswerable":
            if not r.get("question"):
                errors.append(f"{rid}: нет вопроса")
            if not r.get("topic"):
                errors.append(f"{rid}: нет темы для разбиения")
            r["unit_id"] = f"unans::{r.get('topic')}"
            for k in ("doc_id", "page", "quote", "answer"):
                r.pop(k, None)
            continue
        for k in ("question", "answer", "doc_id", "page", "quote"):
            if r.get(k) in (None, ""):
                errors.append(f"{rid}: нет поля {k}")
        doc_id = r.get("doc_id")
        if doc_id not in pages:
            errors.append(f"{rid}: неизвестный документ {doc_id}")
            continue
        r["doc_title"] = docs[doc_id]["title"]
        page = int(r.get("page", 0))
        quote = norm_ws(r.get("quote", ""))
        r["quote"] = quote
        found = [p["page"] for p in pages[doc_id] if quote and quote in norm_ws(p.get("full", ""))]
        if not found:
            # подсказка: поищем по каноническому виду (регистр, дефисы)
            cq = canon(quote)
            found = [p["page"] for p in pages[doc_id] if cq and cq in canon(p.get("full", ""))]
            if found:
                errors.append(f"{rid}: цитата на с. {found}, а указана {page}, или отличается пунктуация")
            else:
                errors.append(f"{rid}: цитаты нет в {doc_id} (указана с. {page}): {quote[:70]}")
        elif page not in found:
            errors.append(f"{rid}: цитата на с. {found}, а указана {page}")
        if len(quote) < 15:
            warnings.append(f"{rid}: короткая цитата {len(quote)}")
        if len(quote) > 450:
            warnings.append(f"{rid}: длинная цитата {len(quote)}")
        # пункт по структурной нарезке
        cq = canon(quote)
        hits = [c for c in chunks_by_doc[doc_id] if cq and cq in canon(c["text"])]
        if hits:
            hits.sort(key=lambda c: len(c["text"]))
            item = hits[0]["item"]
            r["unit_id"] = f"{doc_id}::{item}"
        else:
            warnings.append(f"{rid}: цитата не попала ни в один структурный кусок, беру страницу")
            r["unit_id"] = f"{doc_id}::стр. {page}"

    if args.split:
        rows = assign_splits(rows)
        save_jsonl(qpath, rows)
    elif args.save:
        save_jsonl(qpath, rows)
    ans = [r for r in rows if r.get("kind") == "answerable"]
    un = [r for r in rows if r.get("kind") == "unanswerable"]
    print(f"вопросов: {len(rows)}, с ответом {len(ans)}, без ответа {len(un)}")
    if not args.quiet:
        for w in warnings:
            print("  предупреждение:", w)
        for e in errors:
            print("  ОШИБКА:", e)
    unique_units = len({r.get("unit_id") for r in ans})
    print(f"пунктов (уникальных unit_id): {unique_units}")
    if any("split" in r for r in rows):
        dv = sum(1 for r in rows if r.get("split") == "dev")
        te = sum(1 for r in rows if r.get("split") == "test")
        print(f"dev: {dv}, test: {te}")
        # проверка утечки пунктов между частями
        unit_splits = defaultdict(set)
        for r in rows:
            unit_splits[r["unit_id"]].add(r.get("split"))
            # пункты других документов, где стоит та же цитата
            for doc_id in r.get("also_doc_ids", []):
                for c in chunks_by_doc[doc_id]:
                    if canon(r["quote"]) in canon(c["text"]):
                        unit_splits[f"{doc_id}::{c['item']}"].add(r.get("split"))
        leaks = [u for u, s in unit_splits.items() if len(s) > 1]
        print("утечек пунктов между dev и test:", len(leaks))
        if leaks:
            errors.append(f"утечка пунктов между dev и test: {leaks[:5]}")
            for u in leaks:
                print("  ОШИБКА: пункт в dev и test:", u)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
