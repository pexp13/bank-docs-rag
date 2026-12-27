"""Ответ на вопрос по документам банка.

  python -X utf8 scripts/ask.py "Сколько стоит снять наличные в чужом банкомате?"

Модель берется из .env: подходит любой сервер с API в формате OpenAI (см. .env.example).
С флагом --prompts вместо ответа готовит вопросы test с найденными кусками.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.answer import RULES, build_prompt, search
from rag.retrieval import BM25Retriever, EmbeddingRetriever


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def ask_model(question, chunks):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
    r = client.chat.completions.create(model=os.environ["LLM_MODEL"], temperature=0, messages=[
        {"role": "system", "content": RULES}, {"role": "user", "content": build_prompt(question, chunks)}])
    return r.choices[0].message.content.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--prompts", help="файл для вопросов test с кусками, без эталонных ответов")
    args = ap.parse_args()
    if bool(args.question) == bool(args.prompts):
        ap.error("нужен либо вопрос, либо --prompts")

    path = ROOT / "data/chunks/structural.jsonl"
    chunks = load_jsonl(path)
    bm25 = BM25Retriever(chunks, path, ROOT / "cache")
    emb = EmbeddingRetriever(chunks, path, ROOT / "cache")
    if args.question:
        found = [chunks[i] for i in search(args.question, bm25, emb)]
        print("\n" + ask_model(args.question, found) + "\n")
        for n, c in enumerate(found, 1):
            print(f"[{n}] {c['title']}, {c['item']}, стр. {c['page_start']}")
        return

    questions = [q for q in load_jsonl(ROOT / "questions/questions.jsonl") if q["split"] == "test"]
    random.Random(42).shuffle(questions)
    rows = []
    for n, q in enumerate(questions, 1):
        found = [chunks[i] for i in search(q["question"], bm25, emb)]
        # номер вместо id: по id видно, есть ли у вопроса ответ
        rows.append({"n": n, "id": q["id"], "chunks": [c["chunk_id"] for c in found],
                     "prompt": build_prompt(q["question"], found)})
    out = ROOT / args.prompts
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(out, len(rows))


if __name__ == "__main__":
    main()
