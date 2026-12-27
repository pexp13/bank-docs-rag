import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from rag.answer import REFUSAL, build_prompt, is_refusal
from rag.metrics import mcnemar_exact, ndcg_at, mrr_at, paired_bootstrap, hit_at
from rag.retrieval import attach_indices, relevance_for_question, rrf_fuse
from rag.text import canon, norm_ws, quote_lemma_overlap

ROOT = Path(__file__).resolve().parent.parent


def test_norm_and_canon():
    assert norm_ws("  Счёт  \n открыт ") == "Счёт открыт"
    assert canon("Счёт № 123, открыт!") == "счет 123 открыт"


def test_metrics_toy():
    assert hit_at([9, 1, 2], {1}, 5) == 1.0
    assert hit_at([9, 1, 2], {1, 2}, 5) == 1.0
    assert hit_at([9, 1, 3], {1, 2}, 5) == 1.0
    assert hit_at([9, 2, 3, 4, 5, 1], {1}, 5) == 0.0
    assert mrr_at([9, 1, 2], {1}) == 0.5
    assert mrr_at([9, 8], {1}) == 0.0
    assert ndcg_at([1, 9], {1}) == pytest.approx(1.0)
    assert ndcg_at([9, 1], {1}) == pytest.approx(1 / np.log2(3))


def test_bootstrap_zero_when_same():
    a = np.array([1.0, 0.0, 1.0, 0.5])
    r = paired_bootstrap(a, a, n_boot=100, seed=1)
    assert r["mean"] == 0.0 and r["ci_low"] == 0.0 and r["ci_high"] == 0.0


def test_mcnemar_exact():
    r = mcnemar_exact([0, 0, 1, 1], [1, 0, 1, 0])
    assert r["won"] == 1 and r["lost"] == 1 and r["ties"] == 2
    assert r["p_value"] == pytest.approx(1.0)
    r = mcnemar_exact([0, 0, 0, 0], [1, 1, 1, 1])
    assert r["won"] == 4 and r["lost"] == 0 and r["ties"] == 0
    assert r["p_value"] == pytest.approx(0.125)
    r = mcnemar_exact([0, 0], [0, 0])
    assert r["p_value"] == 1.0


def test_quote_overlap():
    assert quote_lemma_overlap("Курс доллара?", "Курс доллара вырос.") == 1.0
    assert quote_lemma_overlap("Какой курс доллара?", "Погода сегодня солнечная.") == 0.0
    x = quote_lemma_overlap("Какой курс доллара?", "Доллар подорожал.")
    assert 0.0 < x < 1.0


def test_relevance_uses_also_doc_ids():
    chunks = attach_indices([{"doc_id": d, "text": "Лимит до 20:00 по Москве."} for d in ("a", "b", "c")])
    by_doc = {c["doc_id"]: [c] for c in chunks}
    q = {"doc_id": "a", "quote": "до 20:00"}
    assert relevance_for_question(q, by_doc) == {0}
    assert relevance_for_question({**q, "also_doc_ids": ["b"]}, by_doc) == {0, 1}


def test_prompt_and_refusal():
    p = build_prompt("Сколько стоит?", [{"title": "Тарифы", "page_start": 2, "text": "Не взимается"}])
    assert "[1] Тарифы, стр. 2" in p and p.endswith("Вопрос: Сколько стоит?")
    assert is_refusal(REFUSAL) and not is_refusal("Комиссии нет [1].")


def test_rrf_orders_common_hits():
    r1 = [(1, 10.0), (2, 5.0), (3, 1.0)]
    r2 = [(2, 9.0), (1, 8.0), (4, 1.0)]
    out = [i for i, _ in rrf_fuse([r1, r2], k=60)]
    assert out == [1, 2, 3, 4]


@pytest.mark.skipif(not (ROOT / "questions/questions.jsonl").exists(), reason="нет вопросов")
def test_questions_splits_and_quotes():
    rows = [json.loads(l) for l in (ROOT / "questions/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [r for r in rows if r["split"] == "test"]
    assert sum(1 for r in test_rows if r["kind"] == "answerable") == 40
    assert sum(1 for r in test_rows if r["kind"] == "unanswerable") == 25
    assert sum(1 for r in rows if r["split"] == "dev" and r["kind"] == "answerable") >= 100
    by_unit = defaultdict(set)
    for r in rows:
        assert r["split"] in ("dev", "test")
        by_unit[r.get("unit_id") or ("unans::" + r["topic"])].add(r["split"])
        if r["kind"] == "answerable":
            assert r["quote"] and r["doc_id"] and r["page"]
    assert not [u for u, s in by_unit.items() if len(s) > 1]


@pytest.mark.skipif(not (ROOT / "data/chunks/fixed.jsonl").exists(), reason="нет нарезки")
def test_fixed_chunk_sizes():
    chunks = [json.loads(l) for l in (ROOT / "data/chunks/fixed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    toks = [c["n_tokens"] for c in chunks]
    assert max(toks) <= 400
    assert sorted(toks)[len(toks) // 2] >= 300
