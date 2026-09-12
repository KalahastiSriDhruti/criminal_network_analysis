from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
from faker import Faker

from crimenet.schema.artifacts import CallRecord, RunManifest, SightingRecord, TransactionRecord
from crimenet.schema.enums import UNKNOWN, CrimeType, PlateStatus
from crimenet.synth.fir_render import render_fir


@dataclass(frozen=True)
class WorldProfile:
    persons: int
    covert_persons: int
    firs: int
    calls: int
    transactions: int
    vehicles: int
    sightings: int


PROFILES = {
    "stub": WorldProfile(20, 8, 20, 20, 20, 20, 20),
    "smoke": WorldProfile(60, 18, 24, 600, 500, 24, 120),
    "full": WorldProfile(1400, 208, 240, 212000, 180000, 260, 4800),
}

STATIONS = ["Kalyan Road", "Harbour", "Market Yard", "Central", "Shivaji Nagar"]
AREAS = ["Kalyan Road", "Harbour Ward", "Market Yard", "Old Mill Road", "Transit Colony"]
CHANNELS = ["UPI", "IMPS", "NEFT", "cash_deposit"]
TYPOLOGIES = ["normal", "structuring", "rapid_pass_through", "fan_in", "fan_out"]
BASE_TS = datetime(2026, 8, 1, 0, 0, tzinfo=UTC)


def _json_line(model: object) -> str:
    if hasattr(model, "model_dump"):
        value = model.model_dump(mode="json")
    elif hasattr(model, "__dataclass_fields__"):
        value = asdict(model)
    else:
        value = model
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _write_jsonl(path: Path, rows: Iterable[object]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_json_line(row) + "\n")


def _git_sha(project: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(project), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return UNKNOWN


def _phone(index: int, slot: int) -> str:
    return f"+91{7000000000 + index * 3 + slot:010d}"


def _account(index: int) -> str:
    return f"SUTRA{index:08d}"


def _plate(index: int) -> str:
    states = ("MH", "DL", "KA", "GJ", "RJ", "UP")
    return f"{states[index % len(states)]}-{10 + index % 80:02d}-{chr(65 + index % 26)}{chr(65 + (index // 26) % 26)}-{1000 + index:04d}"


def build_world(
    *,
    profile: str,
    seed: int,
    output_root: Path,
    project_root: Path,
    truth_root: Path | None = None,
) -> Path:
    counts = PROFILES[profile]
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    run_number = {"stub": 1, "smoke": 2, "full": 3}[profile]
    run_id = f"2026-09-12_r{run_number:02d}_syn"
    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"immutable run already exists: {run_dir}")
    truth_dir = (truth_root or project_root / "truth") / run_id
    run_dir.mkdir(parents=True)
    truth_dir.mkdir(parents=True)

    persons = []
    for index in range(counts.persons):
        phone_count = 1 + (index % 3)
        persons.append(
            {
                "person_id": f"P-{index + 1:04d}",
                "name": fake.name(),
                "phones": [_phone(index, slot) for slot in range(phone_count)],
                "address": f"{10 + index % 220}, {AREAS[index % len(AREAS)]}",
                "account": _account(index),
                "community": f"C-{index % max(3, counts.covert_persons // 20 + 1):02d}",
                "covert_core": index < counts.covert_persons,
            }
        )
    vehicles = [
        {
            "vehicle_id": f"V-{i + 1:04d}",
            "owner_id": persons[i % len(persons)]["person_id"],
            "plate": _plate(i),
        }
        for i in range(counts.vehicles)
    ]
    network_edges = []
    for index in range(counts.covert_persons):
        network_edges.append(
            {
                "network": "synthetic_covert_core",
                "layer": ("calls", "finance", "association")[index % 3],
                "src": persons[index]["person_id"],
                "dst": persons[(index + 1) % counts.covert_persons]["person_id"],
                "weight": 1 + index % 9,
                "phase": 1 + index % 11,
            }
        )
        if index % 3 == 0:
            network_edges.append(
                {
                    "network": "synthetic_covert_core",
                    "layer": "calls",
                    "src": persons[index]["person_id"],
                    "dst": persons[(index + 7) % counts.covert_persons]["person_id"],
                    "weight": 2 + index % 5,
                    "phase": 1 + index % 11,
                }
            )
    for index in range(counts.covert_persons, counts.persons):
        peer = counts.covert_persons + ((index + 11) % (counts.persons - counts.covert_persons))
        network_edges.append(
            {
                "network": "background",
                "layer": "ordinary_contact",
                "src": persons[index]["person_id"],
                "dst": persons[peer]["person_id"],
                "weight": 1,
                "phase": 1 + index % 11,
            }
        )

    fir_docs, ner_gold, relations_gold, noise_log = [], [], [], []
    crimes = list(CrimeType)
    for index in range(counts.firs):
        person = persons[index % counts.covert_persons]
        vehicle = vehicles[index % len(vehicles)]
        rendered = render_fir(
            fir_id=f"FIR-2026-{index + 1:04d}",
            incident_date=date(2026, 8, 1) + timedelta(days=index % 30),
            station=STATIONS[index % len(STATIONS)],
            subject_name=person["name"],
            subject_phone=person["phones"][0],
            vehicle_plate=vehicle["plate"],
            crime_type=crimes[index % len(crimes)],
            rng=rng,
        )
        fir_docs.append(rendered.document)
        ner_gold.extend(rendered.spans)
        relations_gold.extend(rendered.relations)
        noise_log.extend({"fir_id": rendered.document.fir_id, **item} for item in rendered.noise)

    calls = []
    for index in range(counts.calls):
        edge = network_edges[index % len(network_edges)]
        source = persons[int(edge["src"].split("-")[1]) - 1]
        target = persons[int(edge["dst"].split("-")[1]) - 1]
        calls.append(
            CallRecord(
                call_id=f"C-{index + 1:07d}",
                caller_msisdn=source["phones"][index % len(source["phones"])],
                callee_msisdn=target["phones"][0],
                ts=BASE_TS + timedelta(minutes=(index * 37) % 43200),
                duration_s=12 + (index * 17) % 588,
                tower_id=f"T-{1 + (index * 7) % 120:03d}",
                imei=f"35600000{index % 10000000:07d}",
            )
        )

    transactions = []
    for index in range(counts.transactions):
        source = persons[(index * 7) % len(persons)]
        target = persons[(index * 7 + 13) % len(persons)]
        typology = TYPOLOGIES[index % len(TYPOLOGIES)] if index < counts.covert_persons * 8 else "normal"
        amount = 1000 + ((index * 7919) % 980000)
        if typology == "structuring":
            amount = 850000 + (index % 145000)
        transactions.append(
            TransactionRecord(
                txn_id=f"TXN-{index + 1:07d}",
                src_account=source["account"],
                dst_account=target["account"],
                amount_inr=float(amount),
                ts=BASE_TS + timedelta(minutes=(index * 53) % 43200),
                channel=CHANNELS[index % len(CHANNELS)],
                saml_typology=typology,
                is_flagged=typology != "normal",
            )
        )

    sightings = []
    for index in range(counts.sightings):
        vehicle = vehicles[index % len(vehicles)]
        unreadable = index % 5 == 0
        sightings.append(
            SightingRecord(
                sighting_id=f"S-{index + 1:06d}",
                camera_id=f"CAM-{1 + index % 18:02d}",
                ts=BASE_TS + timedelta(minutes=(index * 97) % 43200),
                crop_path=f"crops/{vehicle['vehicle_id']}/{index + 1:06d}.jpg",
                plate_read=UNKNOWN if unreadable else vehicle["plate"],
                plate_conf=0.0 if unreadable else round(0.82 + (index % 17) / 100, 2),
                plate_status=PlateStatus.UNREADABLE if unreadable else PlateStatus.READ,
                vehicle_id=vehicle["vehicle_id"],
            )
        )

    manifest = RunManifest(
        run_id=run_id,
        git_sha=_git_sha(project_root),
        notebook="A2_build_world",
        started_at=BASE_TS,
        package_versions={"schema": "1.0", "generator": "0.1.0"},
        params={"profile": profile, "seed": seed, **asdict(counts)},
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(run_dir / "00_world_persons.jsonl", persons)
    _write_jsonl(run_dir / "01_fir_docs.jsonl", fir_docs)
    pd.DataFrame([row.model_dump(mode="json") for row in calls]).to_parquet(
        run_dir / "04_cdr_calls.parquet", index=False
    )
    pd.DataFrame([row.model_dump(mode="json") for row in transactions]).to_parquet(
        run_dir / "05_txn_edges.parquet", index=False
    )
    _write_jsonl(run_dir / "06_sightings.jsonl", sightings)
    _write_jsonl(truth_dir / "identities.jsonl", persons)
    _write_jsonl(truth_dir / "edges.jsonl", network_edges)
    _write_jsonl(truth_dir / "ner_gold.jsonl", ner_gold)
    _write_jsonl(truth_dir / "relations_gold.jsonl", relations_gold)
    _write_jsonl(truth_dir / "noise_log.jsonl", noise_log)
    keyplayers = [person["person_id"] for person in persons[: min(22, counts.covert_persons)]]
    (truth_dir / "keyplayers.json").write_text(
        json.dumps(keyplayers, indent=2) + "\n", encoding="utf-8"
    )
    checksums = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "checksums.sha256":
            checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (run_dir / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in checksums.items()), encoding="utf-8"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Project Sutra's deterministic demo world")
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--seed", type=int, default=260903)
    parser.add_argument("--output-root", type=Path, default=Path("data/runs"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--truth-root", type=Path, default=Path("truth"))
    args = parser.parse_args()
    run_dir = build_world(
        profile=args.profile,
        seed=args.seed,
        output_root=args.output_root.resolve(),
        project_root=args.project_root.resolve(),
        truth_root=args.truth_root.resolve(),
    )
    print(run_dir)


if __name__ == "__main__":
    main()
