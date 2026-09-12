from __future__ import annotations

from dataclasses import dataclass
from math import log2

RISK_FEATURE_ALLOWLIST = (
    "fir_count",
    "betweenness_percentile",
    "pagerank_percentile",
    "kpp_neg_fragmentation",
    "bridged_communities",
    "aml_flagged_inbound_inr",
    "structuring_detected",
    "call_burst_detected",
    "colocation_lift",
    "vehicle_incident_locations",
)


@dataclass(frozen=True)
class ScoredContribution:
    feature: str
    raw_value: float
    points: int


def score_features(features: dict[str, float], source_types: set[str]) -> tuple[int, list[ScoredContribution]]:
    unknown = set(features) - set(RISK_FEATURE_ALLOWLIST)
    if unknown:
        raise ValueError(f"risk input contains non-allowlisted features: {sorted(unknown)}")
    if len(source_types) < 2:
        return 0, []
    rules = {
        "fir_count": lambda x: min(18, round(6 * log2(1 + max(0, x)))),
        "betweenness_percentile": lambda x: min(12, round(max(0, x - 0.9) * 120)),
        "pagerank_percentile": lambda x: min(8, round(max(0, x - 0.9) * 80)),
        "kpp_neg_fragmentation": lambda x: 10 if x >= 0.05 else 0,
        "bridged_communities": lambda x: 6 if x >= 2 else 0,
        "aml_flagged_inbound_inr": lambda x: min(16, round(max(0, x) / 250000)),
        "structuring_detected": lambda x: 10 if x >= 1 else 0,
        "call_burst_detected": lambda x: 8 if x >= 1 else 0,
        "colocation_lift": lambda x: 8 if x >= 5 else 0,
        "vehicle_incident_locations": lambda x: 10 if x >= 2 else 0,
    }
    contributions = [
        ScoredContribution(feature=name, raw_value=value, points=rules[name](value))
        for name, value in features.items()
        if rules[name](value) > 0
    ]
    return min(100, sum(item.points for item in contributions)), contributions
