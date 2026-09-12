from __future__ import annotations

from collections.abc import Callable
from typing import Any


def fir_involvement(facts: dict[str, Any]) -> str:
    return f"Named in {int(facts['n'])} source reports: {', '.join(facts['record_ids'])}."


def call_volume_with_flagged(facts: dict[str, Any]) -> str:
    return (
        f"{int(facts['calls'])} calls in {int(facts['days'])} days against a baseline of "
        f"{float(facts['baseline_per_day']):.1f} per day."
    )


def vehicle_colocation(facts: dict[str, Any]) -> str:
    plate = facts["plate"]
    return (
        f"Vehicle {plate} was observed at {facts['location']} on {facts['date']}; "
        f"similarity {float(facts['reid_similarity']):.2f}."
    )


def aml_inbound(facts: dict[str, Any]) -> str:
    return (
        f"₹{int(facts['total_inr']):,} arrived across {int(facts['n_txns'])} transactions "
        f"in {int(facts['window_days'])} days; detector: {facts['typology']}."
    )


TEMPLATES: dict[str, Callable[[dict[str, Any]], str]] = {
    "fir_involvement": fir_involvement,
    "call_volume_with_flagged": call_volume_with_flagged,
    "vehicle_colocation": vehicle_colocation,
    "aml_inbound": aml_inbound,
}


def narrate(template_id: str, facts: dict[str, Any]) -> str:
    try:
        renderer = TEMPLATES[template_id]
    except KeyError as exc:
        raise ValueError(f"unknown evidence template: {template_id}") from exc
    return renderer(facts)

