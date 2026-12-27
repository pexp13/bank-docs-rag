"""Метрики поиска, парный бутстреп и точный тест Макнемара."""
import numpy as np
from scipy.stats import binomtest


def recall_at(ranked_idx, relevant, k=5):
    """Доля релевантных кусков вопроса, попавших в топ-k."""
    if not relevant:
        return 0.0
    return len(set(ranked_idx[:k]) & set(relevant)) / len(relevant)


def mrr_at(ranked_idx, relevant, k=10):
    for rank, i in enumerate(ranked_idx[:k], 1):
        if i in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked_idx, relevant, k=10):
    dcg = 0.0
    for rank, i in enumerate(ranked_idx[:k], 1):
        if i in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    n_rel = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, n_rel + 1))
    return dcg / idcg if idcg else 0.0


def per_question(rankings, relevant_sets):
    """Возвращает словарь метрик -> массив значений по вопросам."""
    return {
        "recall@5": np.array([recall_at(r, rel, 5) for r, rel in zip(rankings, relevant_sets)], dtype=float),
        "mrr@10": np.array([mrr_at(r, rel) for r, rel in zip(rankings, relevant_sets)], dtype=float),
        "ndcg@10": np.array([ndcg_at(r, rel, 10) for r, rel in zip(rankings, relevant_sets)], dtype=float),
    }


def paired_bootstrap(base, other, n_boot=2000, seed=42):
    """Средняя разница other - base и 95% интервал percentile-бутстрепом."""
    base = np.asarray(base, dtype=float)
    other = np.asarray(other, dtype=float)
    diff = other - base
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n": int(n),
        "n_boot": int(n_boot),
    }


def summarize(metric_arrays):
    return {k: float(v.mean()) for k, v in metric_arrays.items()}


def mcnemar_exact(base_hits, other_hits):
    """Точный двусторонний тест Макнемара для парных бинарных попаданий.

    won: вопрос нашел другой метод и не нашел базовый (base=0, other=1);
    lost: наоборот (base=1, other=0); ties: оба нашли или оба промахнулись.
    """
    base = np.asarray(base_hits, dtype=bool)
    other = np.asarray(other_hits, dtype=bool)
    won = int(np.sum(~base & other))
    lost = int(np.sum(base & ~other))
    n = won + lost
    p = 1.0 if n == 0 else float(binomtest(won, n, 0.5).pvalue)
    return {"won": won, "lost": lost, "ties": int(len(base) - n), "p_value": p}
