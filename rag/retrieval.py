"""Поиск по корпусу: BM25 с лемматизацией, эмбеддинги, RRF и реранкер."""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .text import canon, lemma, words


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:10]


def index_text(c):
    """Текст куска для индексации: название документа помогает с продуктами."""
    title = c.get("title") or ""
    return f"{title}\n{c['text']}"


def lemmatize_cached(text, cache):
    out = []
    for w in words(text):
        if w not in cache:
            cache[w] = lemma(w)
        out.append(cache[w])
    return out


class BM25Retriever:
    def __init__(self, chunks, chunks_path, cache_dir):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = file_hash(chunks_path)
        cache_file = cache_dir / f"bm25_tokens_{h}.json"
        if cache_file.exists():
            self.tokens = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            print("  лемматизирую корпус для BM25...")
            t0 = time.time()
            cache = {}
            self.tokens = [lemmatize_cached(index_text(c), cache) for c in chunks]
            cache_file.write_text(json.dumps(self.tokens, ensure_ascii=False), encoding="utf-8")
            print(f"  готово за {time.time() - t0:.1f} с")
        self.cache = {}
        self.bm25 = BM25Okapi(self.tokens)

    def rank(self, query, top_k=None):
        q = lemmatize_cached(query, self.cache)
        scores = self.bm25.get_scores(q)
        order = np.argsort(-scores, kind="stable")
        if top_k is not None:
            order = order[:top_k]
        return [(int(i), float(scores[i])) for i in order]


class EmbeddingRetriever:
    def __init__(self, chunks, chunks_path, cache_dir, model_name="intfloat/multilingual-e5-small",
                 device="cpu"):
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model_name = model_name
        self.is_e5 = "e5" in model_name.lower()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", model_name)
        emb_file = cache_dir / f"emb_{safe}_{file_hash(chunks_path)}.npy"
        ids_file = cache_dir / f"emb_{safe}_{file_hash(chunks_path)}.ids.json"
        self.model = SentenceTransformer(model_name, device=device)
        if emb_file.exists() and ids_file.exists():
            self.embs = np.load(emb_file)
            print(f"  эмбеддинги из кэша: {self.embs.shape}")
        else:
            texts = [("passage: " if self.is_e5 else "") + index_text(c) for c in chunks]
            print(f"  считаю эмбеддинги {model_name}: {len(texts)} кусков...")
            t0 = time.time()
            self.embs = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                          show_progress_bar=False, convert_to_numpy=True).astype("float32")
            np.save(emb_file, self.embs)
            ids_file.write_text(json.dumps([c["chunk_id"] for c in chunks], ensure_ascii=False), encoding="utf-8")
            print(f"  готово за {time.time() - t0:.1f} с")
        self.embs = np.asarray(self.embs, dtype="float32")

    def rank(self, query, top_k=None):
        q = ("query: " if self.is_e5 else "") + query
        v = self.model.encode([q], normalize_embeddings=True, show_progress_bar=False,
                              convert_to_numpy=True).astype("float32")[0]
        scores = self.embs @ v
        order = np.argsort(-scores, kind="stable")
        if top_k is not None:
            order = order[:top_k]
        return [(int(i), float(scores[i])) for i in order]


class Reranker:
    """Кросс-энкодер поверх пула кандидатов гибрида."""

    def __init__(self, model_name="DiTy/cross-encoder-russian-msmarco", device="cpu", max_chars=1200):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.max_chars = max_chars
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query, candidates, chunks):
        """candidates: список (idx, score) в порядке гибрида; возвращает тот же формат."""
        if not candidates:
            return []
        pairs = [(query, index_text(chunks[i])[:self.max_chars]) for i, _ in candidates]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        new = [(i, float(s)) for (i, _), s in zip(candidates, scores)]
        new.sort(key=lambda x: -x[1])
        return new


def rrf_fuse(rankings, k=60, weights=None, top_n=None):
    """Reciprocal Rank Fusion. rankings: список списков (idx, score)."""
    if weights is None:
        weights = [1.0] * len(rankings)
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, (idx, _) in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    order = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    if top_n is not None:
        order = order[:top_n]
    return order


def relevance_for_question(q, chunks_by_doc):
    """Релевантный кусок содержит цитату и взят из документа вопроса.

    also_doc_ids: другие документы, где та же цитата отвечает на тот же вопрос.
    """
    cq = canon(q["quote"])
    docs = [q["doc_id"], *q.get("also_doc_ids", [])]
    return {c["_i"] for d in docs for c in chunks_by_doc[d] if cq in c.get("_canon", "")}


def attach_indices(chunks):
    for i, c in enumerate(chunks):
        c["_i"] = i
        c["_canon"] = canon(c["text"])
    return chunks
