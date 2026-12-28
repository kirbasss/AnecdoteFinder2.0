from __future__ import annotations

import re
from dataclasses import dataclass

_MEANINGFUL_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]{2,}", re.UNICODE)
_LETTER_RE = re.compile(r"[A-Za-zА-Яа-яЁё]", re.UNICODE)
_URL_RE = re.compile(
    r"(https?://|www\.|t\.me/|telegram\.me|vk\.com|ok\.ru|instagram\.com|@[A-Za-z0-9_]{3,})",
    re.IGNORECASE,
)
_SOCIAL_CTA_RE = re.compile(
    r"("
    r"подпис(?:ывайся|ывайтесь|аться)|"
    r"подпиш(?:ись|итесь)|"
    r"наш(?:его|ем|и|а|)?\s+канал|"
    r"ставь\s+лайк|жми\s+лайк|"
    r"сделай\s+репост|оставь\s+комментар"
    r")",
    re.IGNORECASE,
)
_SERVICE_PHRASE_RE = re.compile(
    r"("
    r"читать\s+далее|смотреть\s+дальше|смотри\s+дальше|"
    r"полная\s+версия|следующая\s+часть"
    r")",
    re.IGNORECASE,
)

_EXACT_LOW_QUALITY_KEYS = frozenset(
    {
        "продолжение",
        "читать далее",
        "смотреть дальше",
        "смотри дальше",
        "полная версия",
        "следующая часть",
        "попались",
        "попробовали",
        "улыбнуло",
        "смешно",
        "не смешно",
    },
)

SHORT_SERVICE_TEXT_LENGTH = 140
SHORT_SERVICE_WORD_COUNT = 8


@dataclass(frozen=True)
class JokeQualityAssessment:
    is_acceptable: bool
    reason: str | None = None


def assess_joke_quality(text: str, *, source: str | None = None) -> JokeQualityAssessment:
    stripped = text.strip()
    if not stripped:
        return JokeQualityAssessment(is_acceptable=False, reason="empty")

    # The second half of a split dialogue can itself contain several speakers.
    if source and source.strip() == "samedad/txt2_anekdots":
        return JokeQualityAssessment(is_acceptable=False, reason="detached_reply")
    if re.search(r"\n[ \t]*[-—–]$", stripped):
        return JokeQualityAssessment(is_acceptable=False, reason="unfinished_dialogue")
    if (
        stripped.startswith(("-", "–", "—"))
        and len(stripped.splitlines()) == 1
        and len(stripped) < 80
        and not re.search(r"[А-Яа-яЁё]", stripped)
    ):
        return JokeQualityAssessment(is_acceptable=False, reason="foreign_reply")

    meaningful_words = _MEANINGFUL_WORD_RE.findall(stripped)
    letter_count = len(_LETTER_RE.findall(stripped))
    key = _content_key(stripped)

    if letter_count == 0:
        return JokeQualityAssessment(is_acceptable=False, reason="no_letters")
    if key in _EXACT_LOW_QUALITY_KEYS:
        return JokeQualityAssessment(is_acceptable=False, reason="service_text")
    if len(meaningful_words) <= SHORT_SERVICE_WORD_COUNT and _URL_RE.search(stripped):
        return JokeQualityAssessment(is_acceptable=False, reason="external_link")
    if (
        len(stripped) <= SHORT_SERVICE_TEXT_LENGTH
        and len(meaningful_words) <= SHORT_SERVICE_WORD_COUNT
        and _SOCIAL_CTA_RE.search(stripped)
    ):
        return JokeQualityAssessment(is_acceptable=False, reason="social_cta")
    if (
        len(stripped) <= SHORT_SERVICE_TEXT_LENGTH
        and len(meaningful_words) <= SHORT_SERVICE_WORD_COUNT
        and _SERVICE_PHRASE_RE.search(stripped)
    ):
        return JokeQualityAssessment(is_acceptable=False, reason="service_text")

    return JokeQualityAssessment(is_acceptable=True)


def _content_key(text: str) -> str:
    return " ".join(_MEANINGFUL_WORD_RE.findall(text.casefold()))
