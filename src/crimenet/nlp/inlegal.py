from __future__ import annotations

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
        surface = str(entity.get("text", text[start:end]))
        labels = entity.get("labels", entity.get("label"))
        label = labels[0] if isinstance(labels, list) else labels
        if not label:
            raise ValueError(f"OpenNyAI entity at {start}:{end} has no label")
        if start < 0 or end <= start or end > len(text) or text[start:end] != surface:
            raise ValueError(
                f"OpenNyAI span {start}:{end} for {fir_id} does not match source text"
            )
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
