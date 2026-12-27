"""Делает markdown-таблицы из reports/search_*.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"bm25": "BM25 (лемматизация)", "embed": "Эмбеддинги e5-small",
         "hybrid": "Гибрид RRF", "hybrid_rerank": "Гибрид + реранкер"}
CHUNKERS = {"structural": "по пунктам и разделам", "fixed": "фиксированная 400/80"}


def fmt(x, signed=False):
    s = f"{x:.3f}".replace(".", ",")
    if signed and x > 0:
        s = "+" + s
    s = s.replace("-", "−")
    return s


def make(data, show_diff=True):
    lines = []
    n_boot = data.get("params", {}).get("n_boot", 2000)
    for ch_name, ch in data["chunkers"].items():
        lines.append(f"### {CHUNKERS.get(ch_name, ch_name)}\n")
        lines.append("| Метод | Recall@5 | MRR@10 | nDCG@10 |")
        lines.append("|---|---:|---:|---:|")
        for m, vals in ch["methods"].items():
            lines.append(f"| {NAMES.get(m, m)} | {fmt(vals['recall@5'])} | {fmt(vals['mrr@10'])} | {fmt(vals['ndcg@10'])} |")
        has_diff = any(vals.get("diff_vs_bm25") for vals in ch["methods"].values())
        if show_diff and "bm25" in ch["methods"] and has_diff:
            lines.append("")
            lines.append(f"Разница с BM25 и 95% интервал парного бутстрепа ({n_boot} пересчетов):\n")
            lines.append("| Метод | Δ Recall@5 | Δ MRR@10 | Δ nDCG@10 |")
            lines.append("|---|---|---|---|")
            for m, vals in ch["methods"].items():
                if m == "bm25":
                    continue
                cells = []
                for metric in ("recall@5", "mrr@10", "ndcg@10"):
                    d = vals.get("diff_vs_bm25", {}).get(metric)
                    if not d:
                        cells.append("нет")
                    else:
                        cells.append(f"{fmt(d['mean'], True)} [{fmt(d['ci_low'], True)}; {fmt(d['ci_high'], True)}]")
                lines.append(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")
        if any(vals.get("mcnemar_vs_bm25") for vals in ch["methods"].values()):
            lines.append("")
            lines.append("Точный тест Макнемара против BM25 (вопрос найден, если Recall@5 > 0):\n")
            lines.append("| Метод | Выиграл | Проиграл | Ничья | p-value |")
            lines.append("|---|---:|---:|---:|---:|")
            for m, vals in ch["methods"].items():
                mc = vals.get("mcnemar_vs_bm25")
                if m == "bm25" or not mc:
                    continue
                p = f"{mc['p_value']:.4f}".replace(".", ",")
                lines.append(f"| {NAMES.get(m, m)} | {mc['won']} | {mc['lost']} | {mc['ties']} | {p} |")
        if any(vals.get("by_overlap") for vals in ch["methods"].values()):
            lines.append("")
            lines.append("Совпадение лемм вопроса с цитатой (низкое <= медианы, высокое > медианы):\n")
            lines.append("| Метод | Низкое: n | Низкое: среднее | Низкое: Recall@5 | Высокое: n | Высокое: среднее | Высокое: Recall@5 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for m, vals in ch["methods"].items():
                bo = vals.get("by_overlap")
                if not bo:
                    continue
                lo, hi = bo["low"], bo["high"]
                def num(x):
                    return "нет" if x is None else fmt(x)
                lines.append(f"| {NAMES.get(m, m)} | {lo['n']} | {num(lo['mean_overlap'])} | {num(lo['recall@5'])} | "
                             f"{hi['n']} | {num(hi['mean_overlap'])} | {num(hi['recall@5'])} |")
        lines.append("")
    return "\n".join(lines)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/search_test.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reports/search_tables.md"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    text = make(data) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
