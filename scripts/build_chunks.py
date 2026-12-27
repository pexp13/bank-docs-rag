"""Строит две нарезки корпуса и кладет их в data/chunks/."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.chunking import fixed_chunks, structural_chunks

EX = ROOT / "data/extracted"
OUT = ROOT / "data/chunks"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pages_by_doc = defaultdict(list)
    for line in (EX / "pages.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        pages_by_doc[p["doc_id"]].append(p)
    for v in pages_by_doc.values():
        v.sort(key=lambda x: x["page"])
    docs = json.loads((EX / "docs.json").read_text(encoding="utf-8"))
    meta = {d["doc_id"]: d for d in docs}
    # только документы, по которым есть страницы
    pages_by_doc = {k: v for k, v in pages_by_doc.items() if k in meta}

    struct = structural_chunks(pages_by_doc, meta)
    fixed = fixed_chunks(pages_by_doc, meta)
    for name, chunks in [("structural", struct), ("fixed", fixed)]:
        path = OUT / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
                        encoding="utf-8")
        lens = sorted(len(c["text"]) for c in chunks)
        print(f"{name}: {len(chunks)} кусков, длина символов min={lens[0]} "
              f"median={lens[len(lens) // 2]} max={lens[-1]}")
        if name == "fixed":
            toks = sorted(c.get("n_tokens", 0) for c in chunks)
            print(f"  токенов min={toks[0]} median={toks[len(toks) // 2]} max={toks[-1]}")


if __name__ == "__main__":
    main()
