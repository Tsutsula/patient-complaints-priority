"""Предобработка русского текста."""
import re

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

STOPWORDS = {
    "и", "в", "во", "не", "на", "я", "с", "что", "а", "то", "все", "она",
    "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по",
    "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет", "о",
    "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    tokens = clean_text(text).split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]