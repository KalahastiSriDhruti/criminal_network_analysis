from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from crimenet.analytics.risk import ScoredContribution, score_features
from crimenet.schema.artifacts import (
    AnomalyRecord,
    EvidenceItem,
    RiskAssessment,
    RiskContribution,
)
from crimenet.schema.enums import Provenance, RiskLabel


@dataclass(frozen=True)
class RiskAssembly:
    risk_rows: tuple[dict[str, object], ...]
    evidence: tuple[RiskAssessment, ...]


def _percentiles(values: pd.Series) -> dict[str, float]:
    return dict(zip(values.index, values.rank(method="average", pct=True), strict=True))


def assemble_person_risk(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    metrics: pd.DataFrame,
    anomalies: list[AnomalyRecord],
) -> RiskAssembly:
    person_ids = sorted(nodes.loc[nodes["label"] == "Person", "node_id"])
    node_attrs = {
        row.node_id: json.loads(row.attrs_json) for row in nodes.itertuples(index=False)
    }
    phone_value_to_id = {
        attrs.get("value"): node_id
        for node_id, attrs in node_attrs.items()
        if node_id in set(nodes.loc[nodes["label"] == "Phone", "node_id"])
    }
    owned_phones: dict[str, set[str]] = defaultdict(set)
    owned_accounts: dict[str, set[str]] = defaultdict(set)
    refs_by_person: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in edges.itertuples(index=False):
        refs = json.loads(row.source_refs_json)
        if row.type == "USES" and row.src in person_ids:
            owned_phones[row.src].add(row.dst)
            refs_by_person[row.src]["comms"].extend(refs)
        elif row.type == "OWNS" and row.src in person_ids:
            owned_accounts[row.src].add(row.dst)
        elif row.type == "MENTIONED_IN" and row.src in person_ids:
            refs_by_person[row.src]["fir"].extend(refs)
    call_refs_by_phone: dict[str, list[str]] = defaultdict(list)
    for row in edges.loc[edges["type"] == "CALLED"].itertuples(index=False):
        refs = json.loads(row.source_refs_json)
        call_refs_by_phone[row.src].extend(refs)
        call_refs_by_phone[row.dst].extend(refs)
    for person, phones in owned_phones.items():
        for phone in phones:
            refs_by_person[person]["comms"].extend(call_refs_by_phone[phone][:3])

    finance_by_person: dict[str, dict[str, float]] = defaultdict(
        lambda: {"flagged_inbound_inr": 0.0, "structuring_detected": 0.0}
    )
    account_owners = {
        account: person for person, accounts in owned_accounts.items() for account in accounts
    }
    for row in edges.loc[edges["type"] == "TRANSACTED_WITH"].itertuples(index=False):
        attrs = json.loads(getattr(row, "attrs_json", "{}"))
        refs = json.loads(row.source_refs_json)
        src_owner = account_owners.get(row.src)
        dst_owner = account_owners.get(row.dst)
        if dst_owner and bool(attrs.get("is_flagged", False)):
            finance_by_person[dst_owner]["flagged_inbound_inr"] += float(
                attrs.get("amount_inr", getattr(row, "weight", 0.0))
            )
            refs_by_person[dst_owner]["finance"].extend(refs)
        if attrs.get("typology") == "structuring":
            for owner in {src_owner, dst_owner} - {None}:
                finance_by_person[owner]["structuring_detected"] = 1.0
                refs_by_person[owner]["finance"].extend(refs)

    anomaly_by_person: dict[str, list[AnomalyRecord]] = defaultdict(list)
    phone_owner = {
        phone: person for person, phones in owned_phones.items() for phone in phones
    }
    for anomaly in anomalies:
        for subject in anomaly.subjects:
            phone_id = phone_value_to_id.get(subject)
            person = phone_owner.get(phone_id or "")
            if person:
                anomaly_by_person[person].append(anomaly)

    metric_by_person = {row.node_id: row for row in metrics.itertuples(index=False)}
    betweenness_pct = _percentiles(metrics.set_index("node_id")["betweenness"])
    pagerank_pct = _percentiles(metrics.set_index("node_id")["pagerank"])
    risk_rows: list[dict[str, object]] = []
    assessments: list[RiskAssessment] = []
    for person in person_ids:
        metric = metric_by_person[person]
        person_anomalies = anomaly_by_person[person]
        colocation = max(
            (
                float(item.statistic["lift"])
                for item in person_anomalies
                if item.detector == "colocation_lift"
            ),
            default=0.0,
        )
        features = {
            "fir_count": float(len(refs_by_person[person]["fir"])),
            "betweenness_percentile": betweenness_pct[person],
            "pagerank_percentile": pagerank_pct[person],
            "kpp_neg_fragmentation": float(metric.kpp_neg),
            "bridged_communities": float(metric.bridge),
            "aml_flagged_inbound_inr": finance_by_person[person][
                "flagged_inbound_inr"
            ],
            "structuring_detected": finance_by_person[person][
                "structuring_detected"
            ],
            "call_burst_detected": float(
                any(item.detector == "call_burst" for item in person_anomalies)
            ),
            "colocation_lift": colocation,
        }
        source_types = {key for key, refs in refs_by_person[person].items() if refs}
        score, contributions = score_features(features, source_types)
        evidence_contributions: list[RiskContribution] = []
        evidence_items: list[EvidenceItem] = []
        for contribution in contributions:
            refs = _feature_refs(contribution, refs_by_person[person], person_anomalies)
            evidence_contributions.append(
                RiskContribution(
                    feature=contribution.feature,
                    raw_value=contribution.raw_value,
                    points=contribution.points,
                    source_refs=refs,
                )
            )
            evidence_items.append(
                EvidenceItem(
                    template_id="feature_contribution",
                    facts={
                        "feature": contribution.feature,
                        "raw_value": contribution.raw_value,
                        "points": contribution.points,
                    },
                    source_refs=refs,
                    points=contribution.points,
                    confidence=1.0,
                    provenance=Provenance.INFERRED,
                )
            )
        potential = len(source_types) >= 2 and len(evidence_contributions) >= 2
        label = RiskLabel.POTENTIAL_SUSPECT if potential else RiskLabel.INSUFFICIENT_EVIDENCE
        risk_rows.append(
            {
                "person_id": person,
                "label": label.value,
                "score": score if potential else 0,
                "n_sources": len(source_types),
                "contributions_json": json.dumps(
                    [item.model_dump(mode="json") for item in evidence_contributions],
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            }
        )
        if potential:
            assessments.append(
                RiskAssessment(
                    person_id=person,
                    label=label,
                    score=score,
                    n_source_types=len(source_types),
                    contributions=evidence_contributions,
                    evidence=evidence_items,
                    paths=[],
                    narrative=(
                        f"{len(evidence_contributions)} explainable indicators from "
                        f"{len(source_types)} independent source types require investigator review."
                    ),
                    disclaimer="Prioritisation only. Not a determination of guilt.",
                )
            )
    risk_rows.sort(key=lambda row: (-int(row["score"]), str(row["person_id"])))
    assessments.sort(key=lambda row: (-row.score, row.person_id))
    return RiskAssembly(risk_rows=tuple(risk_rows), evidence=tuple(assessments))


def _feature_refs(
    contribution: ScoredContribution,
    refs: dict[str, list[str]],
    anomalies: list[AnomalyRecord],
) -> list[str]:
    if contribution.feature == "fir_count":
        return list(dict.fromkeys(refs["fir"]))
    if contribution.feature in {"call_burst_detected", "colocation_lift"}:
        detector = "call_burst" if contribution.feature == "call_burst_detected" else "colocation_lift"
        anomaly_refs = [
            ref for item in anomalies if item.detector == detector for ref in item.source_refs
        ]
        if anomaly_refs:
            return list(dict.fromkeys(anomaly_refs))[:20]
    if contribution.feature in {"aml_flagged_inbound_inr", "structuring_detected"}:
        return list(dict.fromkeys(refs["finance"]))[:20]
    return list(dict.fromkeys(refs["comms"]))[:20]
