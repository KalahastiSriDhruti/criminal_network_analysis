from __future__ import annotations

import pytest

from crimenet.eval.ner import exact_span_prf
from crimenet.schema.artifacts import NERSpan
from crimenet.schema.enums import Extractor


def _span(fir_id: str, start: int, end: int, label: str) -> NERSpan:
    return NERSpan(
        fir_id=fir_id,
        start=start,
        end=end,
        text="x" * (end - start),
        label=label,
        score=1.0,
        extractor=Extractor.RULE,
    )


def test_exact_span_prf_uses_offsets_labels_and_explicit_scope() -> None:
    gold = [_span("F-1", 0, 4, "PHONE"), _span("F-1", 8, 12, "VEHICLE")]
    predicted = [
        _span("F-1", 0, 4, "phone"),
        _span("F-1", 7, 12, "VEHICLE"),
        _span("F-1", 20, 24, "PROVISION"),
    ]
    result = exact_span_prf(predicted, gold, labels=["PHONE", "VEHICLE"])
    assert result.true_positives == 1
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5
    assert result.support == 2


def test_exact_span_prf_rejects_missing_scope_and_duplicates() -> None:
    span = _span("F-1", 0, 4, "PHONE")
    with pytest.raises(ValueError, match="at least one"):
        exact_span_prf([span], [span], labels=[])
    with pytest.raises(ValueError, match="duplicate"):
        exact_span_prf([span, span], [span], labels=["PHONE"])
