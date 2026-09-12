from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from crimenet.schema.artifacts import (
    AnomalyRecord,
    ERCluster,
    EvaluationLedger,
    EvaluationMetric,
    EvidenceItem,
    EvidencePath,
    FIRMention,
    FIRMeta,
    MergeEvidence,
    MetricRow,
    RiskAssessment,
    RiskContribution,
)
from crimenet.schema.edges import EdgeRecord
from crimenet.schema.enums import (
    CrimeType,
    EdgeType,
    EntityType,
    Provenance,
    ReviewState,
    RiskLabel,
)
from crimenet.schema.nodes import NodeRecord
from crimenet.synth.world import build_world

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tests" / "fixtures" / "stub_run"
TRUTH = ROOT / "truth" / "2026-09-12_r01_syn"


if TARGET.exists():
    shutil.rmtree(TARGET)
if TRUTH.exists():
    shutil.rmtree(TRUTH)
build_world(profile="stub", seed=260903, output_root=TARGET.parent, project_root=ROOT)
generated = TARGET.parent / "2026-09-12_r01_syn"
generated.rename(TARGET)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: list[object]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            value = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
            handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


fir_docs = read_jsonl(TARGET / "01_fir_docs.jsonl")
gold_spans = read_jsonl(TRUTH / "ner_gold.jsonl")
gold_relations = read_jsonl(TRUTH / "relations_gold.jsonl")
write_jsonl(TARGET / "02_ner_spans.jsonl", gold_spans[:20])

mentions = []
for index, span in enumerate(gold_spans[:20]):
    mentions.append(
        FIRMention(
            mention_id=f"M-{index + 1:04d}",
            fir_id=span["fir_id"],
            type=span["label"],
            surface=span["text"],
            normalised=span["text"].upper(),
            span=(span["start"], span["end"]),
            confidence=span["score"],
            source_ref=f"01_fir_docs.jsonl#{span['fir_id']}:{span['start']}-{span['end']}",
        )
    )
write_jsonl(TARGET / "03_fir_entities.jsonl", mentions)
write_jsonl(TARGET / "03b_fir_relations.jsonl", gold_relations[:20])
write_jsonl(
    TARGET / "03c_fir_meta.jsonl",
    [
        FIRMeta(
            fir_id=doc["fir_id"],
            crime_type=CrimeType(doc["crime_type_hint"]),
            ipc_sections=doc["ipc_sections_raw"],
            mo_embedding_ref=f"07_mo_embed.npy#{index}",
        )
        for index, doc in enumerate(fir_docs[:20])
    ],
)

rng = np.random.default_rng(260903)
embeddings = rng.normal(size=(20, 512)).astype(np.float16)
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True).astype(np.float16)
np.save(TARGET / "07_vehicle_embed.npy", embeddings)
(TARGET / "07_vehicle_ids.json").write_text(
    json.dumps([f"S-{index + 1:06d}" for index in range(20)], indent=2) + "\n",
    encoding="utf-8",
)

clusters = []
nodes = []
edges = []
metrics = []
anomalies = []
risks = []
evidence_rows = []
for index in range(20):
    person_id = f"P-{index + 1:04d}"
    source_a = f"01_fir_docs.jsonl#FIR-2026-{index + 1:04d}:10-20"
    source_b = f"04_cdr_calls.parquet#C-{index + 1:07d}"
    clusters.append(
        ERCluster(
            canonical_id=person_id,
            member_refs=[source_a, source_b],
            merge_evidence=[MergeEvidence(feature="phone_exact", value=1.0, source_refs=[source_a, source_b])],
            confidence=0.9,
            review_state=ReviewState.PENDING,
        )
    )
    nodes.append(
        NodeRecord(
            node_id=person_id,
            label=EntityType.PERSON,
            attrs={"display_name": f"Synthetic Person {index + 1}", "status": "Unknown"},
            provenance=Provenance.EXTRACTED,
            confidence=0.9,
        )
    )
    edges.append(
        EdgeRecord(
            src=person_id,
            dst=f"P-{(index + 1) % 20 + 1:04d}",
            type=EdgeType.CALLED,
            weight=1.0,
            attrs={"phase": 1 + index % 11},
            source_refs=[source_b],
            confidence=0.88,
            provenance=Provenance.EXTRACTED,
        )
    )
    metrics.append(
        MetricRow(
            node_id=person_id,
            degree=2.0,
            betweenness=round(index / 100, 3),
            eigenvector=round((index + 1) / 20, 3),
            pagerank=0.05,
            kpp_neg=0.06 if index < 4 else 0.01,
            community=f"C-{index % 3:02d}",
            bridge=index < 4,
        )
    )
    anomalies.append(
        AnomalyRecord(
            anomaly_id=f"A-{index + 1:04d}",
            detector="call_burst",
            subjects=[person_id],
            window="7d",
            statistic={"observed": 9 + index, "baseline": 1.2},
            threshold={"sigma": 3, "floor": 5},
            source_refs=[source_b],
        )
    )
    contributions = [
        RiskContribution(feature="call_burst_detected", raw_value=1, points=8, source_refs=[source_b]),
        RiskContribution(feature="fir_count", raw_value=2, points=9, source_refs=[source_a]),
    ]
    items = [
        EvidenceItem(template_id="call_volume_with_flagged", facts={"calls": 9 + index}, source_refs=[source_b], points=8, confidence=0.88, provenance=Provenance.INFERRED),
        EvidenceItem(template_id="fir_involvement", facts={"n": 2}, source_refs=[source_a], points=9, confidence=0.94, provenance=Provenance.EXTRACTED),
    ]
    risks.append({"person_id": person_id, "score": 17, "contributions": json.dumps([item.model_dump(mode="json") for item in contributions], separators=(",", ":")), "n_sources": 2})
    evidence_rows.append(
        RiskAssessment(
            person_id=person_id,
            label=RiskLabel.POTENTIAL_SUSPECT,
            score=17,
            n_source_types=2,
            contributions=contributions,
            evidence=items,
            paths=[EvidencePath(to=f"P-{(index + 1) % 20 + 1:04d}", hops=1, via=["CALLED"], refs=[source_b])],
            narrative="Two independent evidence sources require investigator review.",
            disclaimer="Prioritisation only. Not a determination of guilt.",
        )
    )

write_jsonl(TARGET / "08_er_clusters.jsonl", clusters)
pd.DataFrame([row.model_dump(mode="json") for row in nodes]).to_parquet(TARGET / "09_nodes.parquet", index=False)
pd.DataFrame([row.model_dump(mode="json") for row in edges]).to_parquet(TARGET / "10_edges.parquet", index=False)
pd.DataFrame([row.model_dump(mode="json") for row in metrics]).to_parquet(TARGET / "11_metrics.parquet", index=False)
write_jsonl(TARGET / "12_anomalies.jsonl", anomalies)
pd.DataFrame(risks).to_parquet(TARGET / "13_risk.parquet", index=False)
write_jsonl(TARGET / "14_evidence.jsonl", evidence_rows)

ledger = EvaluationLedger(
    run_id="2026-09-12_r01_syn",
    generated_at="2026-08-01T00:00:00Z",
    metrics=[
        EvaluationMetric(stage="entity_resolution", metric="b3_f1", target=0.85, achieved=0.87, passed=True),
        EvaluationMetric(stage="key_player", metric="recall_at_10", target=0.70, achieved=0.70, passed=True),
    ],
)
(TARGET / "15_ledger.json").write_text(
    json.dumps(ledger.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(TARGET)
