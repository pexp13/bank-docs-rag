"""Делает reports/search_tables_dev.md из search_dev.json и rrf_sweep_dev.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"bm25": "BM25 (лемматизация)", "embed": "Эмбеддинги e5-small",
         "hybrid": "Гибрид RRF k=10"}
CHUNKERS = {"structural": "по пунктам и разделам", "fixed": "фиксированная 400/80"}


def fmt(x):
    return f"{x:.3f}".replace(".", ",")


def main():
    d = json.loads((ROOT / "reports/search_dev.json").read_text(encoding="utf-8"))
    sw = json.loads((ROOT / "reports/rrf_sweep_dev.json").read_text(encoding="utf-8"))["rrf_k_sweep"]
    lines = []
    for ch in ("structural", "fixed"):
        chd = d["chunkers"][ch]
        lines.append(f"### {CHUNKERS[ch]}, dev, вопросов {chd['n_questions']}\n")
        lines.append("| Метод | Recall@5 | MRR@10 | nDCG@10 |")
        lines.append("|---|---:|---:|---:|")
        for m, v in chd["methods"].items():
            lines.append(f"| {NAMES.get(m, m)} | {fmt(v['recall@5'])} | {fmt(v['mrr@10'])} | {fmt(v['ndcg@10'])} |")
        lines.append("")
        lines.append("Перебор k для RRF (BM25 и эмбеддинги, без реранжера):\n")
        lines.append("| k | Recall@5 | MRR@10 | nDCG@10 |")
        lines.append("|---:|---:|---:|---:|")
        for k, v in sw[ch].items():
            lines.append(f"| {k} | {fmt(v['recall@5'])} | {fmt(v['mrr@10'])} | {fmt(v['ndcg@10'])} |")
        lines.append("")
    (ROOT / "reports/search_tables_dev.md").write_text("\n".join(lines), encoding="utf-8")
    print("reports/search_tables_dev.md")


if __name__ == "__main__":
    main()
