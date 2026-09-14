from __future__ import annotations

import pytest

from crimenet.nlp.inlegal import spans_from_opennyai_result


def test_adapter_accepts_sentence_level_opennyai_output_and_preserves_roles() -> None:
    text = "Witness Ananya Rao cited section 303 BNS."
    result = {
        "annotations": [
            {
                "start": 0,
                "end": len(text),
                "text": text,
                "entities": [
                    {"start": 8, "end": 18, "text": "Ananya Rao", "labels": ["WITNESS"]},
                    {
                        "start": 25,
                        "end": 40,
                        "text": "section 303 BNS",
                        "labels": ["PROVISION"],
                        "score": 0.91,
                    },
                ],
            }
        ]
    }

    spans = spans_from_opennyai_result("FIR-1", text, result)

    assert [span.label for span in spans] == ["WITNESS", "PROVISION"]
    assert spans[0].score == 0.5
    assert spans[1].score == 0.91
    assert all(text[span.start : span.end] == span.text for span in spans)


def test_adapter_accepts_flat_output_deduplicates_and_rejects_bad_offsets() -> None:
    text = "Nova Traders was named."
    entity = {"start": 0, "end": 12, "text": "Nova Traders", "labels": ["ORG"]}
    spans = spans_from_opennyai_result(
        "FIR-2", text, {"annotations": [entity, entity]}, default_score=0.4
    )
    assert len(spans) == 1
    assert spans[0].score == 0.4

    invalid = {"annotations": [{**entity, "start": 1}]}
    with pytest.raises(ValueError, match="does not match source text"):
        spans_from_opennyai_result("FIR-2", text, invalid)


def test_adapter_restores_exact_source_surface_after_opennyai_title_casing() -> None:
    text = "Accused AKSHAY KUMAR appeared."
    result = {
        "annotations": [
            {
                "start": 8,
                "end": 20,
                "text": "Akshay Kumar",
                "labels": ["OTHER_PERSON"],
            }
        ]
    }

    [span] = spans_from_opennyai_result("FIR-3", text, result)

    assert span.text == "AKSHAY KUMAR"
    assert text[span.start : span.end] == span.text
