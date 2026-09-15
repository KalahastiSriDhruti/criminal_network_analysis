from crimenet.nlp.relations import extract_fir_relations
from crimenet.schema.artifacts import FIRMention


def _mention(mention_id: str, label: str, surface: str, start: int) -> FIRMention:
    return FIRMention(
        mention_id=mention_id,
        fir_id="FIR-1",
        type=label,
        surface=surface,
        normalised=surface,
        span=(start, start + len(surface)),
        confidence=0.9,
        source_ref=f"01_fir_docs.jsonl#FIR-1:{start}-{start + len(surface)}",
    )


def test_explicit_contact_cue_creates_uses_phone_relation() -> None:
    text = "The name Ravi Kumar and contact number +919876543210 appeared in the material."
    person = _mention("person", "PERSON", "Ravi Kumar", text.index("Ravi Kumar"))
    phone = _mention("phone", "PHONE", "+919876543210", text.index("+919876543210"))
    relations = extract_fir_relations("FIR-1", text, [phone, person])
    assert len(relations) == 1
    assert relations[0].relation == "USES_PHONE"
    assert relations[0].head_mention == "person"
    assert relations[0].tail_mention == "phone"


def test_plain_cooccurrence_does_not_create_relation() -> None:
    text = "Ravi Kumar attended. Separately, records contain +919876543210."
    person = _mention("person", "PERSON", "Ravi Kumar", text.index("Ravi Kumar"))
    phone = _mention("phone", "PHONE", "+919876543210", text.index("+919876543210"))
    assert extract_fir_relations("FIR-1", text, [person, phone]) == ()
