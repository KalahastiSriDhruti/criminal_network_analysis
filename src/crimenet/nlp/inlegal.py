from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from crimenet.schema.artifacts import NERSpan
from crimenet.schema.enums import Extractor


def _entities(result: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    for annotation in result.get("annotations", []):
        nested = annotation.get("entities")
        if nested is None:
            yield annotation
        else:
            yield from nested


def _comparable_surface(value: str) -> str:
    normalised_quotes = value.translate(
        str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
    ).replace("'", "")
    return re.sub(r"\s+", " ", normalised_quotes).strip().casefold()


def _comparable_boundary_surface(value: str) -> str:
    normalised_quotes = value.translate(
        str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
    ).replace("'", "")
    return re.sub(r"\s+", " ", normalised_quotes).casefold()


def _realign_surface(
    text: str,
    reported_surface: str,
    start: int,
    end: int,
    *,
    boundary_window: int = 2,
) -> tuple[int, int] | None:
    """Repair only a unique, exact-normalised match near upstream offsets."""

    expected = _comparable_boundary_surface(reported_surface)
    matches = [
        (candidate_start, candidate_end)
        for candidate_start in range(max(0, start - boundary_window), start + boundary_window + 1)
        for candidate_end in range(
            max(candidate_start + 1, end - boundary_window),
            min(len(text), end + boundary_window) + 1,
        )
        if _comparable_boundary_surface(text[candidate_start:candidate_end]) == expected
    ]
    return matches[0] if len(matches) == 1 else None


def spans_from_opennyai_result(
    fir_id: str,
    text: str,
    result: Mapping[str, Any],
    *,
    default_score: float = 0.5,
) -> list[NERSpan]:
    """Convert current or legacy OpenNyAI output to the frozen span contract.

    OpenNyAI does not expose calibrated per-entity probabilities. Its missing scores are
    deliberately represented by the neutral ``default_score`` rather than invented certainty.
    Original legal labels remain in ``02_ner_spans`` so roles such as WITNESS survive auditing;
    the merge layer maps them to the graph-facing PERSON type.
    """

    spans: list[NERSpan] = []
    seen: set[tuple[int, int, str]] = set()
    for entity in _entities(result):
        start = int(entity["start"])
        end = int(entity["end"])
        reported_surface = str(entity.get("text", text[start:end]))
        labels = entity.get("labels", entity.get("label"))
        label = labels[0] if isinstance(labels, list) else labels
        if not label:
            raise ValueError(f"OpenNyAI entity at {start}:{end} has no label")
        if start < 0 or end <= start or end > len(text):
            raise ValueError(
                f"OpenNyAI span {start}:{end} for {fir_id} does not match source text"
            )
        surface = text[start:end]
        if _comparable_surface(surface) != _comparable_surface(reported_surface):
            repaired = _realign_surface(text, reported_surface, start, end)
            if repaired is None:
                raise ValueError(
                    f"OpenNyAI span {start}:{end} for {fir_id} does not match source text: "
                    f"source={surface!r}, reported={reported_surface!r}"
                )
            start, end = repaired
            surface = text[start:end]
        key = (start, end, str(label))
        if key in seen:
            continue
        seen.add(key)
        raw_score = entity.get("score", entity.get("confidence", default_score))
        spans.append(
            NERSpan(
                fir_id=fir_id,
                start=start,
                end=end,
                text=surface,
                label=str(label).upper(),
                score=float(raw_score),
                extractor=Extractor.INLEGALNER,
            )
        )
    return sorted(spans, key=lambda span: (span.start, span.end, span.label))
