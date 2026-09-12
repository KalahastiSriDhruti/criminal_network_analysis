from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from crimenet.nlp.rules import extract_rule_hits
from crimenet.schema.artifacts import FIRMention, NERSpan
from crimenet.schema.enums import Extractor

STRUCTURAL_LABELS = frozenset({"PHONE", "VEHICLE", "AMOUNT", "ACCOUNT", "IFSC"})
FIR_MODEL_LABELS = frozenset({"PERSON", "ORGANISATION"})
LEGAL_LABELS = frozenset({"STATUTE", "PROVISION"})

LABEL_ALIASES = {
    "PETITIONER": "PERSON",
    "RESPONDENT": "PERSON",
    "WITNESS": "PERSON",
    "OTHER_PERSON": "PERSON",
    "ORG": "ORGANISATION",
    "GPE": "LOCATION",
    "MSISDN": "PHONE",
    "PLATE": "VEHICLE",
}

DEFAULT_EXTRACTOR_ORDER = {
    Extractor.FINETUNED: 3,
    Extractor.INLEGALNER: 2,
    Extractor.RULE: 1,
}


@dataclass(frozen=True)
class EntityCandidate:
    candidate_id: str
    fir_id: str
    start: int
    end: int
    surface: str
    label: str
    normalised: str
    confidence: float
    extractor: Extractor
    source_ref: str

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class MergeDecision:
    winner: EntityCandidate
    alternatives: tuple[EntityCandidate, ...]


@dataclass(frozen=True)
class MergeResult:
    mentions: tuple[FIRMention, ...]
    decisions: tuple[MergeDecision, ...]
    candidates: tuple[EntityCandidate, ...]


def canonical_label(label: str) -> str:
    cleaned = label.strip().upper().replace("-", "_").replace(" ", "_")
    return LABEL_ALIASES.get(cleaned, cleaned)


def _preferred_extractor(label: str) -> Extractor | None:
    if label in STRUCTURAL_LABELS:
        return Extractor.RULE
    if label in FIR_MODEL_LABELS:
        return Extractor.FINETUNED
    if label in LEGAL_LABELS:
        return Extractor.INLEGALNER
    return None


def _precedence(candidate: EntityCandidate) -> int:
    preferred = _preferred_extractor(candidate.label)
    if preferred is not None:
        if candidate.extractor == preferred:
            return 30
        fallback = {
            Extractor.FINETUNED: 20,
            Extractor.INLEGALNER: 15,
            Extractor.RULE: 10,
        }
        return fallback[candidate.extractor]
    return DEFAULT_EXTRACTOR_ORDER[candidate.extractor] * 10


def _normalise_model_surface(label: str, surface: str) -> str:
    compact = re.sub(r"\s+", " ", surface).strip()
    if label in {"IFSC", "STATUTE", "PROVISION", "VEHICLE"}:
        return compact.upper()
    return compact


def _stable_id(prefix: str, *parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(payload).hexdigest()[:16]}"


def _overlaps(left: EntityCandidate, right: EntityCandidate) -> bool:
    return left.start < right.end and right.start < left.end


def _candidate_sort_key(candidate: EntityCandidate) -> tuple[object, ...]:
    return (
        -_precedence(candidate),
        -candidate.length,
        -candidate.confidence,
        candidate.start,
        candidate.end,
        candidate.label,
        candidate.candidate_id,
    )


def _rule_normalisations(text: str) -> Mapping[tuple[int, int, str, str], str]:
    return {
        (hit.start, hit.end, hit.label, hit.text): hit.normalised
        for hit in extract_rule_hits(text)
    }


def _to_candidate(fir_id: str, text: str, span: NERSpan) -> EntityCandidate:
    if span.fir_id != fir_id:
        raise ValueError(f"span belongs to {span.fir_id}, expected {fir_id}")
    if span.end > len(text) or text[span.start : span.end] != span.text:
        raise ValueError(
            f"span {span.start}:{span.end} for {span.fir_id} does not match FIR text"
        )

    label = canonical_label(span.label)
    extractor = Extractor(span.extractor)
    rule_values = _rule_normalisations(text) if extractor == Extractor.RULE else {}
    normalised = rule_values.get(
        (span.start, span.end, label, span.text),
        _normalise_model_surface(label, span.text),
    )
    source_ref = f"01_fir_docs.jsonl#{fir_id}:{span.start}-{span.end}"
    candidate_id = _stable_id(
        "cand",
        fir_id,
        span.start,
        span.end,
        label,
        normalised,
        extractor.value,
    )
    return EntityCandidate(
        candidate_id=candidate_id,
        fir_id=fir_id,
        start=span.start,
        end=span.end,
        surface=span.text,
        label=label,
        normalised=normalised,
        confidence=span.score,
        extractor=extractor,
        source_ref=source_ref,
    )


def merge_fir_spans(fir_id: str, text: str, spans: Iterable[NERSpan]) -> MergeResult:
    """Resolve overlapping NER candidates without discarding the audit trail.

    Every input candidate remains in ``MergeResult.candidates`` and should be persisted in
    ``02_ner_spans.jsonl``. Only the winners become the frozen ``03_fir_entities`` contract.
    """

    candidates = tuple(_to_candidate(fir_id, text, span) for span in spans)
    ranked = sorted(candidates, key=_candidate_sort_key)

    winners: list[EntityCandidate] = []
    suppressed_by: dict[str, str] = {}
    for candidate in ranked:
        suppressor = next((winner for winner in winners if _overlaps(candidate, winner)), None)
        if suppressor is None:
            winners.append(candidate)
        else:
            suppressed_by[candidate.candidate_id] = suppressor.candidate_id

    winners.sort(key=lambda candidate: (candidate.start, candidate.end, candidate.label))
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    decisions = tuple(
        MergeDecision(
            winner=winner,
            alternatives=tuple(
                sorted(
                    (
                        candidate_by_id[candidate_id]
                        for candidate_id, winner_id in suppressed_by.items()
                        if winner_id == winner.candidate_id
                    ),
                    key=_candidate_sort_key,
                )
            ),
        )
        for winner in winners
    )

    mentions = tuple(
        FIRMention(
            mention_id=_stable_id(
                "mention",
                winner.fir_id,
                winner.start,
                winner.end,
                winner.label,
                winner.normalised,
            ),
            fir_id=winner.fir_id,
            type=winner.label,
            surface=winner.surface,
            normalised=winner.normalised,
            span=(winner.start, winner.end),
            confidence=winner.confidence,
            source_ref=winner.source_ref,
        )
        for winner in winners
    )
    return MergeResult(mentions=mentions, decisions=decisions, candidates=candidates)
