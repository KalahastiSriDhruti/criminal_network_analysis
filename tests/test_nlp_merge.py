from __future__ import annotations

from crimenet.nlp.merge import canonical_label, merge_fir_spans
from crimenet.nlp.rules import extract_rule_spans
from crimenet.schema.artifacts import NERSpan
from crimenet.schema.enums import Extractor


def _span(
    fir_id: str,
    text: str,
    surface: str,
    label: str,
    extractor: Extractor,
    score: float,
    *,
    occurrence: int = 0,
) -> NERSpan:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(surface, start + 1)
    return NERSpan(
        fir_id=fir_id,
        start=start,
        end=start + len(surface),
        text=surface,
        label=label,
        score=score,
        extractor=extractor,
    )


def test_merge_applies_label_specific_extractor_precedence() -> None:
    fir_id = "FIR-2026-0099"
    text = "Witness Ananya Rao cited section 303 BNS and phone +91 9876543210."
    spans = [
        _span(fir_id, text, "Ananya Rao", "WITNESS", Extractor.INLEGALNER, 0.99),
        _span(fir_id, text, "Ananya Rao", "PERSON", Extractor.FINETUNED, 0.87),
        _span(fir_id, text, "section 303 BNS", "PROVISION", Extractor.FINETUNED, 0.98),
        _span(fir_id, text, "section 303 BNS", "PROVISION", Extractor.INLEGALNER, 0.82),
        _span(fir_id, text, "+91 9876543210", "PHONE", Extractor.FINETUNED, 0.99),
        *extract_rule_spans(fir_id, text),
    ]

    result = merge_fir_spans(fir_id, text, spans)

    assert [(mention.type, mention.surface) for mention in result.mentions] == [
        ("PERSON", "Ananya Rao"),
        ("PROVISION", "section 303 BNS"),
        ("PHONE", "+91 9876543210"),
    ]
    assert [decision.winner.extractor for decision in result.decisions] == [
        Extractor.FINETUNED,
        Extractor.INLEGALNER,
        Extractor.RULE,
    ]
    assert all(decision.alternatives for decision in result.decisions)
    assert len(result.candidates) == len(spans)
    assert result.mentions[-1].normalised == "+919876543210"


def test_merge_prefers_longer_span_and_preserves_loser() -> None:
    fir_id = "FIR-2026-0100"
    text = "The witness was Ravi Kumar Singh near the gate."
    short = _span(fir_id, text, "Ravi Kumar", "PERSON", Extractor.FINETUNED, 0.99)
    long = _span(fir_id, text, "Ravi Kumar Singh", "PERSON", Extractor.FINETUNED, 0.80)

    result = merge_fir_spans(fir_id, text, [short, long])

    assert [mention.surface for mention in result.mentions] == ["Ravi Kumar Singh"]
    assert [candidate.surface for candidate in result.decisions[0].alternatives] == ["Ravi Kumar"]


def test_merge_is_stable_and_rejects_offsets_that_do_not_match() -> None:
    fir_id = "FIR-2026-0101"
    text = "Organisation Nova Traders was named."
    span = _span(fir_id, text, "Nova Traders", "ORG", Extractor.INLEGALNER, 0.9)
    first = merge_fir_spans(fir_id, text, [span])
    second = merge_fir_spans(fir_id, text, [span])
    assert first.mentions[0].mention_id == second.mentions[0].mention_id
    assert canonical_label("other person") == "PERSON"

    invalid = span.model_copy(update={"text": "Wrong Traders"})
    try:
        merge_fir_spans(fir_id, text, [invalid])
    except ValueError as exc:
        assert "does not match FIR text" in str(exc)
    else:
        raise AssertionError("mismatched offsets must fail")
