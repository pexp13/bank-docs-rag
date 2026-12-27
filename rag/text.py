"""Нормализация текста, лемматизация и проверка цитат."""
import re
from functools import lru_cache

import pymorphy3

_WORD = re.compile(r"[а-яa-z0-9]+")
_NONWORD = re.compile(r"[^а-яa-z0-9]+")
_morph = pymorphy3.MorphAnalyzer()


def norm_ws(text):
    """Пробелы и переносы к одному виду, регистр и пунктуация сохраняются."""
    return " ".join((text or "").replace("\xa0", " ").split())


def norm_lower(text):
    return norm_ws(text).replace("ё", "е").replace("Ё", "Е").lower()


def canon(text):
    """Канонический вид для сравнения цитаты с куском: только буквы и цифры."""
    return _NONWORD.sub(" ", norm_lower(text)).strip()


def words(text):
    return _WORD.findall(norm_lower(text))


@lru_cache(maxsize=200_000)
def lemma(word):
    return _morph.parse(word)[0].normal_form


def lemmatize(text):
    return [lemma(w) for w in words(text)]


def is_subsequence(needle, haystack):
    """Все слова needle встречаются в haystack по порядку (терпит разрывы)."""
    it = iter(haystack)
    return all(w in it for w in needle)


def quote_lemma_overlap(question, quote):
    """Доля словоупотреблений вопроса, чья лемма есть в цитате."""
    q_lemmas = lemmatize(question)
    if not q_lemmas:
        return 0.0
    quote_lemmas = set(lemmatize(quote))
    return sum(1 for l in q_lemmas if l in quote_lemmas) / len(q_lemmas)
