"""Перебор k для RRF на dev: пишет reports/rrf_sweep_dev.json."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.metrics import per_question, summarize
from rag.retrieval import BM25Retriever, EmbeddingRetriever, attach_indices, relevance_for_question, rrf_fuse

KS = [10, 60, 100]


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    questions = [q for q in load_jsonl(ROOT / "questions/questions.jsonl")
                 if q["kind"] == "answerable" and q.get("split") == "dev"]
    out = {"split": "dev", "n_questions": len(questions), "rrf_k_sweep": {}}
    for ch_name in ("structural", "fixed"):
        cpath = ROOT / f"data/chunks/{ch_name}.jsonl"
        chunks = attach_indices(load_jsonl(cpath))
        by_doc = defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append(c)
        rel_sets = [relevance_for_question(q, by_doc) for q in questions]
        bm25 = BM25Retriever(chunks, cpath, ROOT / "cache")
        emb = EmbeddingRetriever(chunks, cpath, ROOT / "cache", "intfloat/multilingual-e5-small", "cpu")
        rb = [bm25.rank(q["question"], top_k=100) for q in questions]
        re = [emb.rank(q["question"], top_k=100) for q in questions]
        out["rrf_k_sweep"][ch_name] = {}
        for k in KS:
            rankings = [[i for i, _ in rrf_fuse([rb[i], re[i]], k=k, top_n=100)]
                        for i in range(len(questions))]
            m = summarize(per_question(rankings, rel_sets))
            out["rrf_k_sweep"][ch_name][str(k)] = m
            print(ch_name, "k =", k, {x: round(v, 3) for x, v in m.items()})
    dst = ROOT / "reports/rrf_sweep_dev.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("сохранено:", dst)


if __name__ == "__main__":
    main()
