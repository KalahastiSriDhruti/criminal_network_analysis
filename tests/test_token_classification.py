from __future__ import annotations

import numpy as np
import pytest

from crimenet.nlp.token_classification import (
    BIO_LABELS,
    align_bio_labels,
    decode_bio_predictions,
    stratified_fir_split,
    validate_gold_spans,
)
from crimenet.schema.artifacts import FIRDocument, NERSpan
from crimenet.schema.enums import CrimeType, Extractor


def _document(fir_id: str, crime_type: CrimeType = CrimeType.THEFT) -> FIRDocument:
    return FIRDocument(
        fir_id=fir_id,
        station="Central",
        date="2026-08-01",
        text="A" * 100,
        crime_type_hint=crime_type,
        ipc_sections_raw=["BNS 303"],
    )


def _span(fir_id: str, start: int = 10, end: int = 20) -> NERSpan:
    return NERSpan(
        fir_id=fir_id,
        start=start,
        end=end,
        text="A" * (end - start),
        label="PERSON",
        score=1.0,
        extractor=Extractor.RULE,
    )


def test_stratified_split_is_deterministic_and_disjoint() -> None:
    documents = [
        _document(f"FIR-{crime.value}-{index}", crime)
        for crime in (CrimeType.THEFT, CrimeType.ROBBERY)
        for index in range(6)
    ]
    first = stratified_fir_split(documents)
    second = stratified_fir_split(reversed(documents))
    assert first == second
    assert len(first.train) == 8
    assert len(first.validation) == 2
    assert len(first.test) == 2
    assert not set(first.train) & set(first.validation)
    assert not set(first.train) & set(first.test)
    assert not set(first.validation) & set(first.test)


def test_gold_alignment_rejects_wrong_surface() -> None:
    document = _document("FIR-1")
    with pytest.raises(ValueError, match="does not align"):
        validate_gold_spans(
            {document.fir_id: document},
            [_span(document.fir_id).model_copy(update={"text": "wrong"})],
        )


def test_bio_alignment_handles_special_and_overflow_tokens() -> None:
    labels = {label: index for index, label in enumerate(BIO_LABELS)}
    span = _span("FIR-1", 10, 20)
    assert align_bio_labels(
        [(0, 0), (10, 14), (14, 20), (21, 25)], [span], label_to_id=labels
    ) == [-100, labels["B-PERSON"], labels["I-PERSON"], labels["O"]]
    assert align_bio_labels([(14, 20)], [span], label_to_id=labels) == [labels["I-PERSON"]]


def test_decode_repairs_orphan_i_and_preserves_offsets() -> None:
    label_ids = {index: label for index, label in enumerate(BIO_LABELS)}
    person_i = BIO_LABELS.index("I-PERSON")
    outside = BIO_LABELS.index("O")

    def logits(best: int) -> np.ndarray:
        values = np.full(len(BIO_LABELS), -5.0)
        values[best] = 5.0
        return values

    spans = decode_bio_predictions(
        fir_id="FIR-1",
        text="Alpha Rao outside",
        token_predictions={
            (0, 5): logits(person_i),
            (6, 9): logits(person_i),
            (10, 17): logits(outside),
        },
        id_to_label=label_ids,
    )
    assert [(span.start, span.end, span.text, span.label) for span in spans] == [
        (0, 9, "Alpha Rao", "PERSON")
    ]
