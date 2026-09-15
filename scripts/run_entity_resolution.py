from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from crimenet.resolve.cluster import resolve_records
from crimenet.resolve.records import IdentityRecord
from crimenet.schema.artifacts import FIRDocument, FIRMention


def _load_jsonl(path: Path, model: type) -> list:
    return [
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"append-only entity-resolution output already exists: {path}")
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def run(run_dir: Path) -> dict[str, int]:
    firs = {
        fir.fir_id: fir
        for fir in _load_jsonl(run_dir / "01_fir_docs.jsonl", FIRDocument)
    }
    mentions = _load_jsonl(run_dir / "03_fir_entities.jsonl", FIRMention)
    by_fir: dict[str, list[FIRMention]] = defaultdict(list)
    for mention in mentions:
        by_fir[mention.fir_id].append(mention)

    records: list[IdentityRecord] = []
    for fir_id, fir_mentions in sorted(by_fir.items()):
        fir = firs[fir_id]
        phones = tuple(
            mention.normalised for mention in fir_mentions if mention.type == "PHONE"
        )
        accounts = tuple(
            mention.normalised for mention in fir_mentions if mention.type == "ACCOUNT"
        )
        vehicles = tuple(
            mention.normalised for mention in fir_mentions if mention.type == "VEHICLE"
        )
        for person in (mention for mention in fir_mentions if mention.type == "PERSON"):
            records.append(
                IdentityRecord(
                    ref_id=person.mention_id,
                    source_ref=person.source_ref,
                    surface_name=person.surface,
                    fir_id=fir_id,
                    party_key=person.mention_id,
                    phones=phones,
                    primary_phone=phones[0] if phones else "",
                    accounts=accounts,
                    vehicles=vehicles,
                    district=fir.station,
                    observed_at=datetime.combine(fir.date, datetime.min.time(), tzinfo=UTC),
                )
            )
    if not records:
        raise ValueError("no PERSON mentions were available for entity resolution")

    result = resolve_records(records)
    cluster_path = run_dir / "08_er_clusters.jsonl"
    review_path = run_dir / "08_er_review_queue.jsonl"
    _write_jsonl(
        cluster_path,
        [cluster.model_dump(mode="json") for cluster in result.clusters],
    )
    _write_jsonl(
        review_path,
        [
            {
                "pair": decision.pair,
                "features": decision.features.values,
                "probability": decision.probability,
                "band": decision.band.value,
                "deterministic_reason": decision.deterministic_reason or "Unknown",
            }
            for decision in result.pair_decisions
            if decision.band.value == "review"
        ],
    )
    return {
        "record_count": len(records),
        "cluster_count": len(result.clusters),
        "candidate_pair_count": result.blocked_pair_count,
        "review_pair_count": sum(
            decision.band.value == "review" for decision in result.pair_decisions
        ),
        "max_cluster_size": max(len(cluster.member_refs) for cluster in result.clusters),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve FIR person mentions without truth inputs")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.run_dir.resolve())
    print("P4_RESOLUTION_COMPLETE", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
