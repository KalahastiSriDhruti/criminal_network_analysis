from __future__ import annotations

from crimenet.nlp.merge import merge_fir_spans
from crimenet.nlp.relations import extract_fir_relations
from crimenet.nlp.rules import extract_rule_spans


def extract_adhoc(fir_id: str, text: str) -> dict:
    """Run the deterministic CPU-safe layer without implying model inference."""

    spans = extract_rule_spans(fir_id, text)
    result = merge_fir_spans(fir_id, text, spans)
    relations = extract_fir_relations(fir_id, text, result.mentions)
    return {
        "fir_id": fir_id,
        "mode": "rule_fallback",
        "model_used": False,
        "warning": (
            "The fine-tuned nine-type model is not available in this deployment. "
            "Results contain only deterministic PHONE, VEHICLE, AMOUNT, PROVISION, "
            "ACCOUNT, and IFSC patterns."
        ),
        "spans": [span.model_dump(mode="json") for span in spans],
        "mentions": [mention.model_dump(mode="json") for mention in result.mentions],
        "relations": [relation.model_dump(mode="json") for relation in relations],
    }
