"""Ответ языковой модели по найденным кускам документов."""
from .retrieval import rrf_fuse

REFUSAL = "В документах этого нет."
RULES = f"""Ты помощник клиента банка. Отвечай на вопрос только по фрагментам документов.
- Ответь коротко, в одном-двух предложениях, по-русски.
- В конце укажи номер фрагмента, откуда взят ответ, например [2].
- Цифры, сроки и условия бери только из фрагментов, ничего не додумывай.
- Если во фрагментах нет ответа именно на этот вопрос, напиши ровно: {REFUSAL}"""


def search(question, bm25, emb, k=10, top_n=5):
    """Гибридный поиск: индексы лучших кусков."""
    ranked = rrf_fuse([bm25.rank(question, top_k=100), emb.rank(question, top_k=100)], k=k, top_n=top_n)
    return [i for i, _ in ranked]


def build_prompt(question, chunks):
    parts = [f"[{n}] {c['title']}, стр. {c['page_start']}\n{c['text']}" for n, c in enumerate(chunks, 1)]
    return "Фрагменты:\n\n" + "\n\n".join(parts) + f"\n\nВопрос: {question}"


def is_refusal(text):
    return REFUSAL.rstrip(".").lower() in text.lower()
