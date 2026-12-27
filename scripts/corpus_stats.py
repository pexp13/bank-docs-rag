"""Собирает отчет о корпусе, нарезках и вопросах в reports/corpus_stats.json."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.chunking import FIXED_OVERLAP, FIXED_TARGET


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))["sources"]
    docs = json.loads((ROOT / "data/extracted/docs.json").read_text(encoding="utf-8"))
    stats = {
        "sources_total": len(sources),
        "sources_by_kind": dict(Counter(s["kind"] for s in sources)),
        "sources_by_category": dict(Counter(s.get("category") for s in sources)),
        "docs_extracted": len(docs),
        "pdf_pages": sum(d["pages"] for d in docs if d["kind"] == "pdf"),
        "html_pages": sum(d["pages"] for d in docs if d["kind"] == "html"),
        "chars_total": sum(d["chars"] for d in docs),
        "tables_total": sum(d["tables"] for d in docs),
        "pdf_with_tables": sum(1 for d in docs if d["kind"] == "pdf" and d["tables"] > 0),
    }
    for name in ("structural", "fixed"):
        chunks = load_jsonl(ROOT / f"data/chunks/{name}.jsonl")
        lens = [len(c["text"]) for c in chunks]
        stats[f"chunks_{name}"] = {
            "count": len(chunks),
            "median_chars": int(statistics.median(lens)),
            "min_chars": min(lens),
            "max_chars": max(lens),
            "docs_covered": len({c["doc_id"] for c in chunks}),
        }
        if name == "fixed":
            toks = [c.get("n_tokens", 0) for c in chunks]
            stats["chunks_fixed"].update({
                "median_tokens": int(statistics.median(toks)),
                "min_tokens": min(toks),
                "max_tokens": max(toks),
                "overlap_tokens": FIXED_OVERLAP,
                "target_tokens": FIXED_TARGET,
            })
    qs = load_jsonl(ROOT / "questions/questions.jsonl")
    ans = [q for q in qs if q["kind"] == "answerable"]
    un = [q for q in qs if q["kind"] == "unanswerable"]
    stats["questions"] = {
        "answerable": len(ans),
        "unanswerable": len(un),
        "answerable_dev": sum(1 for q in ans if q.get("split") == "dev"),
        "answerable_test": sum(1 for q in ans if q.get("split") == "test"),
        "unanswerable_dev": sum(1 for q in un if q.get("split") == "dev"),
        "unanswerable_test": sum(1 for q in un if q.get("split") == "test"),
        "unique_units": len({q.get("unit_id") for q in ans}),
        "docs_with_questions": len({q["doc_id"] for q in ans}),
        "quote_chars_median": int(statistics.median(len(q["quote"]) for q in ans)),
    }
    out = ROOT / "reports/corpus_stats.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
