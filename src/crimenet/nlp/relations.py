from __future__ import annotations

import re
from collections.abc import Iterable

from crimenet.schema.artifacts import FIRMention, FIRRelation

CONTACT_CUE = re.compile(
    r"\b(?:contact|mobile|phone)\s+(?:number|no\.?|was)\b",
    re.IGNORECASE,
)


def extract_fir_relations(
    fir_id: str,
    text: str,
    mentions: Iterable[FIRMention],
) -> tuple[FIRRelation, ...]:
    """Extract high-precision relations from explicit linguistic cues, not co-occurrence."""

    scoped = sorted(
        (mention for mention in mentions if mention.fir_id == fir_id),
        key=lambda mention: mention.span,
    )
    people = [mention for mention in scoped if mention.type == "PERSON"]
    phones = [mention for mention in scoped if mention.type == "PHONE"]
    relations: list[FIRRelation] = []
    for person in people:
        candidates: list[tuple[int, FIRMention]] = []
        for phone in phones:
            if phone.span[0] < person.span[1]:
                continue
            between = text[person.span[1] : phone.span[0]]
            if len(between) <= 80 and CONTACT_CUE.search(between):
                candidates.append((phone.span[0] - person.span[1], phone))
        if not candidates:
            continue
        _, phone = min(candidates, key=lambda item: item[0])
        relations.append(
            FIRRelation(
                fir_id=fir_id,
                head_mention=person.mention_id,
                tail_mention=phone.mention_id,
                relation="USES_PHONE",
                confidence=min(person.confidence, phone.confidence),
                evidence_span=(person.span[0], phone.span[1]),
            )
        )
    return tuple(relations)
