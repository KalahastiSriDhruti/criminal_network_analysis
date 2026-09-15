from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from crimenet.schema.artifacts import FIRDocument, NERSpan
from crimenet.schema.enums import Extractor

FIR_ENTITY_LABELS = (
    "PERSON",
    "ORGANISATION",
    "LOCATION",
    "DATE",
    "STATUTE",
    "PHONE",
    "VEHICLE",
    "AMOUNT",
    "PROVISION",
)


def bio_label_names(labels: Sequence[str] = FIR_ENTITY_LABELS) -> tuple[str, ...]:
    normalised = tuple(label.strip().upper() for label in labels)
    if not normalised or any(not label for label in normalised):
        raise ValueError("entity labels must be non-empty")
    if len(normalised) != len(set(normalised)):
        raise ValueError("entity labels must be unique")
    return ("O", *(value for label in normalised for value in (f"B-{label}", f"I-{label}")))


BIO_LABELS = bio_label_names()


@dataclass(frozen=True)
class FIRSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def as_dict(self) -> dict[str, tuple[str, ...]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def _group_seed(seed: int, group: str) -> int:
    digest = hashlib.sha256(f"{seed}\x1f{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def stratified_fir_split(
    documents: Iterable[FIRDocument],
    *,
    seed: int = 260903,
    train_fraction: float = 2 / 3,
    validation_fraction: float = 1 / 6,
) -> FIRSplit:
    """Make a deterministic crime-type-stratified train/validation/test split."""

    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must leave a test split")

    groups: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for document in documents:
        if document.fir_id in seen:
            raise ValueError(f"duplicate FIR document: {document.fir_id}")
        seen.add(document.fir_id)
        groups[str(document.crime_type_hint)].append(document.fir_id)
    if not seen:
        raise ValueError("at least one FIR document is required")

    partitions: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for group, fir_ids in sorted(groups.items()):
        if len(fir_ids) < 3:
            raise ValueError(f"crime type {group!r} needs at least three FIRs")
        ordered = sorted(fir_ids)
        random.Random(_group_seed(seed, group)).shuffle(ordered)
        train_end = round(len(ordered) * train_fraction)
        validation_end = train_end + round(len(ordered) * validation_fraction)
        train_end = min(max(train_end, 1), len(ordered) - 2)
        validation_end = min(max(validation_end, train_end + 1), len(ordered) - 1)
        partitions["train"].extend(ordered[:train_end])
        partitions["validation"].extend(ordered[train_end:validation_end])
        partitions["test"].extend(ordered[validation_end:])

    return FIRSplit(
        train=tuple(sorted(partitions["train"])),
        validation=tuple(sorted(partitions["validation"])),
        test=tuple(sorted(partitions["test"])),
    )


def validate_gold_spans(
    documents: Mapping[str, FIRDocument],
    spans: Iterable[NERSpan],
    *,
    labels: Sequence[str] = FIR_ENTITY_LABELS,
) -> dict[str, tuple[NERSpan, ...]]:
    allowed = frozenset(label.upper() for label in labels)
    grouped: dict[str, list[NERSpan]] = defaultdict(list)
    for span in spans:
        document = documents.get(span.fir_id)
        if document is None:
            raise ValueError(f"gold span references unknown FIR: {span.fir_id}")
        label = span.label.strip().upper()
        if label not in allowed:
            raise ValueError(f"unsupported FIR entity label: {span.label}")
        if span.end > len(document.text) or document.text[span.start : span.end] != span.text:
            raise ValueError(f"gold span does not align to {span.fir_id}: {span.start}:{span.end}")
        grouped[span.fir_id].append(span.model_copy(update={"label": label}))

    missing = sorted(set(documents) - set(grouped))
    if missing:
        raise ValueError(f"FIR documents without gold spans: {missing[:5]}")
    result: dict[str, tuple[NERSpan, ...]] = {}
    for fir_id, values in grouped.items():
        ordered = sorted(values, key=lambda span: (span.start, span.end, span.label))
        for left, right in pairwise(ordered):
            if left.end > right.start:
                raise ValueError(f"overlapping gold spans in {fir_id}")
        result[fir_id] = tuple(ordered)
    return result


def align_bio_labels(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[NERSpan],
    *,
    label_to_id: Mapping[str, int],
) -> list[int]:
    """Align exact character spans to one tokenizer overflow window."""

    output: list[int] = []
    for start, end in offsets:
        if start == end:
            output.append(-100)
            continue
        matches = [span for span in spans if start < span.end and span.start < end]
        if not matches:
            output.append(label_to_id["O"])
            continue
        if len(matches) != 1:
            raise ValueError(f"token {start}:{end} overlaps multiple gold spans")
        span = matches[0]
        prefix = "B" if start == span.start else "I"
        output.append(label_to_id[f"{prefix}-{span.label.upper()}"])
    return output


def decode_bio_predictions(
    *,
    fir_id: str,
    text: str,
    token_predictions: Mapping[tuple[int, int], np.ndarray],
    id_to_label: Mapping[int, str],
) -> list[NERSpan]:
    """Average overflow-window logits and decode one exact-span prediction sequence."""

    current: dict[str, object] | None = None
    decoded: list[NERSpan] = []

    def close() -> None:
        nonlocal current
        if current is None:
            return
        start = int(current["start"])
        end = int(current["end"])
        scores = current["scores"]
        assert isinstance(scores, list)
        decoded.append(
            NERSpan(
                fir_id=fir_id,
                start=start,
                end=end,
                text=text[start:end],
                label=str(current["label"]),
                score=float(sum(scores) / len(scores)),
                extractor=Extractor.FINETUNED,
            )
        )
        current = None

    for (start, end), logits in sorted(token_predictions.items()):
        values = np.asarray(logits, dtype=np.float64)
        shifted = values - values.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        label_id = int(probabilities.argmax())
        encoded = id_to_label[label_id]
        score = float(probabilities[label_id])
        if encoded == "O":
            close()
            continue
        prefix, label = encoded.split("-", 1)
        if prefix == "B" or current is None or current["label"] != label:
            close()
            current = {"start": start, "end": end, "label": label, "scores": [score]}
        else:
            current["end"] = end
            scores = current["scores"]
            assert isinstance(scores, list)
            scores.append(score)
    close()
    return decoded
