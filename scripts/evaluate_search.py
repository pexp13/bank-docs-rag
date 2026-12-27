"""Считает метрики поиска на dev или test.

Пример:
  python -X utf8 scripts/evaluate_search.py --split dev --chunkers structural,fixed --methods bm25,embed,hybrid --out reports/search_dev.json
  python -X utf8 scripts/evaluate_search.py --split test --chunkers structural,fixed --methods bm25,embed,hybrid,hybrid_rerank --out reports/search_test.json --details reports/private/search_details_test.json

Дефолты --rrf-k 10 и --cand-n 15 выбраны на dev.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.metrics import mcnemar_exact, paired_bootstrap, per_question, summarize
from rag.retrieval import (BM25Retriever, EmbeddingRetriever, Reranker, attach_indices,
                           relevance_for_question, rrf_fuse)
from rag.text import quote_lemma_overlap

ALL_METHODS = ["bm25", "embed", "hybrid", "hybrid_rerank"]


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunkers", default="structural,fixed")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--rrf-k", type=int, default=10)
    ap.add_argument("--cand-n", type=int, default=15)
    ap.add_argument("--emb-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--rerank-model", default="DiTy/cross-encoder-russian-msmarco")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--details", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="первые N вопросов, для быстрой проверки")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    chunkers = [c.strip() for c in args.chunkers.split(",") if c.strip()]
    questions = [q for q in load_jsonl(ROOT / "questions/questions.jsonl")
                 if q["kind"] == "answerable" and (args.split == "all" or q.get("split") == args.split)]
    if args.limit:
        questions = questions[:args.limit]
    print(f"вопросов с ответом ({args.split}): {len(questions)}")

    reranker = Reranker(args.rerank_model, device=args.device) if "hybrid_rerank" in methods else None
    overlaps = np.array([quote_lemma_overlap(q["question"], q["quote"]) for q in questions])
    overlap_median = float(np.median(overlaps)) if len(overlaps) else 0.0
    low_mask = overlaps <= overlap_median
    high_mask = overlaps > overlap_median
    result = {"split": args.split, "methods": methods, "chunkers": {},
              "params": {"rrf_k": args.rrf_k, "cand_n": args.cand_n,
                         "emb_model": args.emb_model, "rerank_model": args.rerank_model,
                         "n_boot": args.n_boot},
              "lexical_overlap": {
                  "definition": "доля словоупотреблений вопроса, чья лемма встречается в цитате",
                  "mean": float(overlaps.mean()) if len(overlaps) else 0.0,
                  "median": overlap_median,
                  "low_n": int(low_mask.sum()), "high_n": int(high_mask.sum()),
                  "split_rule": "низкое совпадение <= медианы, высокое > медианы",
              }}
    details = []
    for ch_name in chunkers:
        cpath = ROOT / f"data/chunks/{ch_name}.jsonl"
        chunks = attach_indices(load_jsonl(cpath))
        by_doc = defaultdict(list)
        for c in chunks:
            by_doc[c["doc_id"]].append(c)
        rel_sets = [relevance_for_question(q, by_doc) for q in questions]
        print(f"\n[{ch_name}] кусков {len(chunks)}")

        bm25 = BM25Retriever(chunks, cpath, ROOT / "cache") if ("bm25" in methods or "hybrid" in methods or "hybrid_rerank" in methods) else None
        emb = EmbeddingRetriever(chunks, cpath, ROOT / "cache", args.emb_model, args.device) if ("embed" in methods or "hybrid" in methods or "hybrid_rerank" in methods) else None

        rankings = {}
        for method in methods:
            t0 = time.time()
            all_rank = []
            for qi, q in enumerate(questions):
                if method == "bm25":
                    ranked = bm25.rank(q["question"])
                elif method == "embed":
                    ranked = emb.rank(q["question"])
                elif method == "hybrid":
                    rb = bm25.rank(q["question"], top_k=100)
                    re = emb.rank(q["question"], top_k=100)
                    ranked = rrf_fuse([rb, re], k=args.rrf_k, top_n=100)
                elif method == "hybrid_rerank":
                    rb = bm25.rank(q["question"], top_k=100)
                    re = emb.rank(q["question"], top_k=100)
                    fused = rrf_fuse([rb, re], k=args.rrf_k, top_n=100)
                    pool = fused[:args.cand_n]
                    rer = reranker.rerank(q["question"], pool, chunks)
                    rest = [x for x in fused[args.cand_n:]]
                    ranked = rer + rest
                else:
                    raise ValueError(method)
                all_rank.append([i for i, _ in ranked])
                if args.details:
                    rel = rel_sets[qi]
                    first = next((r for r, (i, _) in enumerate(ranked, 1) if i in rel), None)
                    details.append({
                        "chunker": ch_name, "method": method, "question_id": q["id"],
                        "question": q["question"], "doc_id": q["doc_id"],
                        "overlap": float(overlaps[qi]),
                        "first_relevant_rank": first,
                        "top5": [{"rank": r, "chunk_id": chunks[i]["chunk_id"],
                                  "doc_id": chunks[i]["doc_id"], "item": chunks[i]["item"],
                                  "page": chunks[i]["page_start"],
                                  "relevant": i in rel,
                                  "text": chunks[i]["text"][:350]}
                                 for r, (i, _) in enumerate(ranked[:5], 1)],
                    })
            rankings[method] = all_rank
            print(f"  {method}: {time.time() - t0:.1f} с")

        method_metrics = {}
        arrays = {}
        for method in methods:
            arrays[method] = per_question(rankings[method], rel_sets)
            m = summarize(arrays[method])
            m["diff_vs_bm25"] = {}
            m["mcnemar_vs_bm25"] = {}
            if "bm25" in arrays:
                for metric in arrays[method]:
                    m["diff_vs_bm25"][metric] = paired_bootstrap(
                        arrays["bm25"][metric], arrays[method][metric], n_boot=args.n_boot)
                if method != "bm25":
                    base_hit = arrays["bm25"]["recall@5"] > 0
                    other_hit = arrays[method]["recall@5"] > 0
                    m["mcnemar_vs_bm25"] = {
                        **mcnemar_exact(base_hit, other_hit),
                        "rule": "вопрос найден, если Recall@5 > 0",
                    }
            def group(mask):
                n = int(mask.sum())
                if n == 0:
                    return {"n": 0, "mean_overlap": None, "recall@5": None,
                            "mrr@10": None, "ndcg@10": None}
                return {
                    "n": n,
                    "mean_overlap": float(overlaps[mask].mean()),
                    "recall@5": float(arrays[method]["recall@5"][mask].mean()),
                    "mrr@10": float(arrays[method]["mrr@10"][mask].mean()),
                    "ndcg@10": float(arrays[method]["ndcg@10"][mask].mean()),
                }
            m["by_overlap"] = {"low": group(low_mask), "high": group(high_mask)}
            method_metrics[method] = m
            print(f"  {method}: Recall@5={m['recall@5']:.3f} MRR@10={m['mrr@10']:.3f} nDCG@10={m['ndcg@10']:.3f}")
        result["chunkers"][ch_name] = {"n_chunks": len(chunks), "n_questions": len(questions),
                                      "methods": method_metrics}
    if args.out:
        out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\nсохранено:", out)
    if args.details:
        dp = ROOT / args.details if not Path(args.details).is_absolute() else Path(args.details)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details) + "\n", encoding="utf-8")
        print("детали:", dp)


if __name__ == "__main__":
    main()
