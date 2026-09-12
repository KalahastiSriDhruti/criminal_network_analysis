from __future__ import annotations

from crimenet.nlp.rules import extract_rule_hits, extract_rule_spans


def _by_label(text: str) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for hit in extract_rule_hits(text):
        grouped.setdefault(hit.label, []).append(hit)
    return grouped


def test_rules_extract_and_normalise_fir_identifiers() -> None:
    text = (
        "He called +91 9876543210 and referred to vehicle ts 9 ab 1234 and 22 BH 4455 AA. "
        "The transfer of Rs. 1,25,000.50 went to account no. 123456789012 at HDFC0001234. "
        "The case was entered u/s 379 r/w 34 IPC and under section 303 BNS."
    )
    grouped = _by_label(text)
    assert [hit.normalised for hit in grouped["PHONE"]] == ["+919876543210"]
    assert [hit.normalised for hit in grouped["VEHICLE"]] == [
        "TS-09-AB-1234",
        "22-BH-4455-AA",
    ]
    assert grouped["AMOUNT"][0].normalised == "12500050"
    assert grouped["ACCOUNT"][0].normalised == "123456789012"
    assert grouped["IFSC"][0].normalised == "HDFC0001234"
    assert len(grouped["PROVISION"]) == 2
    for span in extract_rule_spans("FIR-1", text):
        assert text[span.start : span.end] == span.text


def test_rules_handle_indian_amount_words_and_reject_bad_identifiers() -> None:
    text = (
        "The demand was five lakh rupees and then 2 crore. Aadhaar 9876 5432 1098 was supplied. "
        "Plate ZZ-09-AB-1234 is not an Indian state code and account 1234 is too short."
    )
    grouped = _by_label(text)
    assert [hit.normalised for hit in grouped["AMOUNT"]] == ["50000000", "2000000000"]
    assert "PHONE" not in grouped
    assert "VEHICLE" not in grouped
    assert "ACCOUNT" not in grouped


def test_rules_extract_bare_bns_ipc_and_nested_ndps_provisions() -> None:
    text = "Recorded under BNS 305, BNS 331 and NDPS 20(b)(ii); earlier IPC 379 applied."
    provisions = _by_label(text)["PROVISION"]
    assert [hit.normalised for hit in provisions] == [
        "BNS 305",
        "BNS 331",
        "NDPS 20(B)(II)",
        "IPC 379",
    ]
