from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from crimenet.eval.entity_resolution import evaluate_entity_resolution
from crimenet.resolve.blocking import candidate_pairs
from crimenet.resolve.cluster import resolve_records
from crimenet.resolve.normalise import normalise_name, normalise_phone
from crimenet.resolve.records import IdentityRecord


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(f"append-only benchmark output already exists: {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, values: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"append-only benchmark output already exists: {path}")
    path.write_text(
        "".join(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n" for value in values),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _truth_map(
    *,
    spans_by_fir: dict[str, dict[str, dict]],
    identities: list[dict],
    noise: list[dict],
) -> dict[str, str]:
    mapping = {
        row["fir_id"]: row["person_id"]
        for row in noise
        if row["fir_id"] != "WORLD"
    }
    by_phone = {
        normalise_phone(phone): row["person_id"]
        for row in identities
        for phone in row["phones"]
    }
    by_name = {
        normalise_name(name): row["person_id"]
        for row in identities
        for name in (row["name"], *row["aliases"])
    }
    for fir_id, spans in spans_by_fir.items():
        if fir_id in mapping:
            continue
        person_id = by_phone.get(normalise_phone(spans["PHONE"]["text"]))
        person_id = person_id or by_name.get(normalise_name(spans["PERSON"]["text"]))
        if not person_id:
            raise ValueError(f"could not recover hidden identity for {fir_id}")
        mapping[fir_id] = person_id
    return mapping


def run(project_root: Path, run_id: str, output_dir: Path) -> dict:
    run_dir = project_root / "data" / "runs" / run_id
    truth_dir = project_root / "truth" / run_id
    firs = {row["fir_id"]: row for row in _read_jsonl(run_dir / "01_fir_docs.jsonl")}
    spans_by_fir: dict[str, dict[str, dict]] = defaultdict(dict)
    for span in _read_jsonl(truth_dir / "ner_gold.jsonl"):
        if span["label"] in {"PERSON", "PHONE"}:
            spans_by_fir[span["fir_id"]][span["label"]] = span
    if len(spans_by_fir) != len(firs) or any(
        set(spans) != {"PERSON", "PHONE"} for spans in spans_by_fir.values()
    ):
        raise ValueError("benchmark requires exactly one gold PERSON and PHONE span per FIR")

    records: list[IdentityRecord] = []
    for fir_id, spans in sorted(spans_by_fir.items()):
        person = spans["PERSON"]
        phone = spans["PHONE"]
        fir = firs[fir_id]
        records.append(
            IdentityRecord(
                ref_id=f"{fir_id}:PERSON:{person['start']}",
                source_ref=(
                    f"01_fir_docs.jsonl#{fir_id}:{person['start']}-{person['end']}"
                ),
                surface_name=person["text"],
                fir_id=fir_id,
                primary_phone=phone["text"],
                district=fir["station"],
                observed_at=datetime.fromisoformat(fir["date"]).replace(tzinfo=UTC),
            )
        )

    result = resolve_records(records)
    predicted = {
        ref: cluster.canonical_id for cluster in result.clusters for ref in cluster.member_refs
    }
    truth_by_fir = _truth_map(
        spans_by_fir=spans_by_fir,
        identities=_read_jsonl(truth_dir / "identities.jsonl"),
        noise=_read_jsonl(truth_dir / "noise_log.jsonl"),
    )
    truth = {record.ref_id: truth_by_fir[record.fir_id] for record in records}
    blocked = candidate_pairs(records)
    metrics = evaluate_entity_resolution(predicted, truth, blocked_pairs=blocked)
    metric_values = asdict(metrics)
    gates = {
        "b3_f1_at_least_0_85": metrics.b3_f1 >= 0.85,
        "pairwise_f1_at_least_0_90": metrics.pairwise_f1 >= 0.90,
        "blocking_pair_completeness_at_least_0_98": (
            metrics.blocking_pair_completeness >= 0.98
        ),
        "blocking_fraction_under_0_01": metrics.blocking_fraction < 0.01,
        "max_cluster_size_at_most_8": max(len(cluster.member_refs) for cluster in result.clusters)
        <= 8,
        "all_merges_have_evidence": all(
            cluster.merge_evidence for cluster in result.clusters if len(cluster.member_refs) > 1
        ),
    }
    if not all(gates.values()):
        failed = [name for name, passed in gates.items() if not passed]
        raise RuntimeError(f"entity-resolution benchmark gates failed: {failed}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cluster_path = output_dir / "08_er_clusters.jsonl"
    decisions_path = output_dir / "08_er_pair_decisions.jsonl"
    metrics_path = output_dir / "08_er_metrics.json"
    _write_jsonl(
        cluster_path,
        [cluster.model_dump(mode="json") for cluster in result.clusters],
    )
    _write_jsonl(
        decisions_path,
        [
            {
                "pair": decision.pair,
                "features": decision.features.values,
                "probability": decision.probability,
                "band": decision.band.value,
                "deterministic_reason": decision.deterministic_reason or "Unknown",
            }
            for decision in result.pair_decisions
        ],
    )
    summary = {
        "benchmark": "gold mention boundaries; hidden identity labels used only for evaluation",
        "run_id": run_id,
        "record_count": len(records),
        "cluster_count": len(result.clusters),
        "candidate_pair_count": result.blocked_pair_count,
        "full_pair_count": result.full_pair_count,
        "metrics": metric_values,
        "gates": gates,
    }
    _write_json(metrics_path, summary)
    summary["sha256"] = {
        path.name: _sha256(path) for path in (cluster_path, decisions_path, metrics_path)
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the isolated r04 entity-resolution benchmark")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", default="2026-09-12_r04_syn")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/entity_resolution_r04_benchmark"),
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = args.project_root / output_dir
    summary = run(args.project_root, args.run_id, output_dir)
    print("P4_BENCHMARK_COMPLETE", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
