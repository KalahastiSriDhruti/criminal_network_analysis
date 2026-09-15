from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

HONORIFICS = frozenset(
    {
        "adv",
        "dr",
        "kum",
        "late",
        "md",
        "miss",
        "mohammad",
        "mohammed",
        "mohd",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sh",
        "shri",
        "shrimat",
        "shrimati",
        "smt",
    }
)
RELATION_MARKERS = frozenset({"do", "d/o", "so", "s/o", "wo", "w/o"})


def _latin_fold(value: str) -> str:
    """Return a stable Latin representation when an optional transliterator exists."""

    if any("\u0900" <= char <= "\u097f" for char in value):
        try:
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate

            value = transliterate(value, sanscript.DEVANAGARI, sanscript.ITRANS)
        except (ImportError, KeyError, TypeError, ValueError):
            pass
    folded = unicodedata.normalize("NFKD", value)
    return "".join(char for char in folded if not unicodedata.combining(char))


def normalise_name(value: str) -> str:
    value = _latin_fold(value).casefold()
    value = re.sub(r"\b([sdw])\s*/\s*o\b", r"\1o", value)
    tokens = re.findall(r"[a-z0-9]+", value)
    tokens = [
        token
        for token in tokens
        if token not in HONORIFICS and token not in RELATION_MARKERS
    ]
    return " ".join(tokens)


def name_tokens(value: str) -> tuple[str, ...]:
    return tuple(token for token in normalise_name(value).split() if token)


def name_initial(value: str) -> str:
    tokens = name_tokens(value)
    return tokens[0][0] if tokens else ""


def surname(value: str) -> str:
    tokens = name_tokens(value)
    if not tokens:
        return ""
    non_initials = [token for token in tokens if len(token) > 1]
    return non_initials[-1] if non_initials else tokens[-1]


@lru_cache(maxsize=4096)
def double_metaphone(value: str) -> tuple[str, str]:
    """Return primary/secondary surname keys with a dependency-free fallback."""

    cleaned = re.sub(r"[^a-z]", "", _latin_fold(value).casefold())
    if not cleaned:
        return "", ""
    try:
        from metaphone import doublemetaphone

        primary, secondary = doublemetaphone(cleaned)
        return primary or "", secondary or ""
    except ImportError:
        # Conservative consonant skeleton. Production installs may add ``Metaphone``;
        # this fallback keeps blocking deterministic in minimal/offline deployments.
        substitutions = (
            ("ph", "f"),
            ("bh", "b"),
            ("dh", "d"),
            ("gh", "g"),
            ("kh", "k"),
            ("sh", "s"),
            ("th", "t"),
            ("ch", "c"),
        )
        for source, target in substitutions:
            cleaned = cleaned.replace(source, target)
        skeleton = cleaned[0] + re.sub(r"[aeiouy]", "", cleaned[1:])
        skeleton = re.sub(r"(.)\1+", r"\1", skeleton).upper()[:8]
        return skeleton, ""


def normalise_phone(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) > 10 and digits.startswith("91"):
        digits = digits[-10:]
    return digits


def phone_last4(value: str) -> str:
    digits = normalise_phone(value)
    return digits[-4:] if len(digits) >= 4 else ""


def normalise_plate(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def normalise_identifier(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def normalise_district(value: str) -> str:
    return re.sub(r"\s+", " ", _latin_fold(value).casefold()).strip()
