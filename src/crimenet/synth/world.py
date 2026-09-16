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

from crimenet.schema.artifacts import (
    CallRecord,
    IdentityRegistryRecord,
    RunManifest,
    SightingRecord,
    TransactionRecord,
)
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
RUN_NUMBERS = {"stub": 1, "smoke": 2, "full": 5}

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


def _alias(name: str, index: int) -> str:
    first = name.split()[0]
    suffixes = ("Bhai", "Anna", "Master", "Chotu", "Raja")
    return f"{first} {suffixes[index % len(suffixes)]}"


def _sample_indices(rng: random.Random, population: int, rate: float) -> set[int]:
    target = round(population * rate)
    return set(rng.sample(range(population), target))


def load_and_map_covert_edges(
    path: Path, persons: list[dict], covert_persons: int
) -> list[dict]:
    """Map published topology labels onto synthetic identities without leaking source identities."""

    source = pd.read_csv(path)
    labels = sorted(set(source["src"]) | set(source["dst"]))
    mapping = {
        label: persons[index % covert_persons]["person_id"] for index, label in enumerate(labels)
    }
    aggregate: dict[tuple[str, str, str, str, int], float] = {}
    for row in source.itertuples(index=False):
        src, dst = mapping[row.src], mapping[row.dst]
        if src == dst:
            continue
        key = (str(row.network), str(row.layer), src, dst, int(row.phase))
        aggregate[key] = aggregate.get(key, 0.0) + float(row.weight)
    return [
        {
            "network": network,
            "layer": layer,
            "src": src,
            "dst": dst,
            "weight": weight,
            "phase": phase,
        }
        for (network, layer, src, dst, phase), weight in sorted(aggregate.items())
    ]


def derive_structural_keyplayers(
    edges: list[dict], *, limit: int, seed: int
) -> tuple[list[str], dict]:
    """Create a transparent synthetic structural-role benchmark.

    This is deliberately not described as real-world guilt or as a court outcome. It
    ranks only the planted non-background topology and keeps the recipe beside the
    answer key so evaluation cannot silently depend on record order.
    """

    roles: dict[str, dict[str, object]] = {}
    for edge in edges:
        if str(edge["network"]) == "background":
            continue
        src, dst = str(edge["src"]), str(edge["dst"])
        weight = float(edge["weight"])
        for person_id, neighbour in ((src, dst), (dst, src)):
            role = roles.setdefault(
                person_id,
                {"layers": set(), "phases": set(), "neighbours": set(), "weight": 0.0},
            )
            role["layers"].add(str(edge["layer"]))
            role["phases"].add(int(edge["phase"]))
            role["neighbours"].add(neighbour)
            role["weight"] = float(role["weight"]) + weight

    def tie_breaker(person_id: str) -> str:
        return hashlib.sha256(f"{seed}:{person_id}".encode()).hexdigest()

    ranked = sorted(
        roles,
        key=lambda person_id: (
            -len(roles[person_id]["layers"]),
            -len(roles[person_id]["phases"]),
            -float(roles[person_id]["weight"]),
            -len(roles[person_id]["neighbours"]),
            tie_breaker(person_id),
        ),
    )
    selected = ranked[: min(limit, len(ranked))]
    metadata = {
        "benchmark": "synthetic_structural_roles_v1",
        "description": (
            "Synthetic structural-role recovery target; not a determination of guilt "
            "and not a list of real-world trial participants."
        ),
        "source": "truth/edges.jsonl non-background topology",
        "selection_order": [
            "cross_layer_count_desc",
            "phase_persistence_desc",
            "weighted_degree_desc",
            "unique_neighbour_count_desc",
            "seeded_hash_tiebreak",
        ],
        "seed": seed,
        "limit": limit,
        "selected_count": len(selected),
    }
    return selected, metadata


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
    # Full runs r03/r04 are frozen. Registry and benchmark corrections start at r05.
    run_number = RUN_NUMBERS[profile]
    run_id = f"2026-09-12_r{run_number:02d}_syn"
    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"immutable run already exists: {run_dir}")
    truth_dir = (truth_root or project_root / "truth") / run_id
    run_dir.mkdir(parents=True)
    truth_dir.mkdir(parents=True)

    alias_person_indices = _sample_indices(rng, counts.persons, 0.12)
    persons = []
    for index in range(counts.persons):
        phone_count = 1 + (index % 3)
        name = fake.name()
        persons.append(
            {
                "person_id": f"P-{index + 1:04d}",
                "name": name,
                "aliases": [_alias(name, index)] if index in alias_person_indices else [],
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
    covert_source = project_root / "data" / "covert" / "edges.csv"
    if profile == "full" and covert_source.exists():
        network_edges = load_and_map_covert_edges(
            covert_source, persons=persons, covert_persons=counts.covert_persons
        )
    else:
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

    fir_docs, ner_gold, relations_gold = [], [], []
    noise_log = [
        {
            "fir_id": "WORLD",
            "person_id": persons[index]["person_id"],
            "kind": "alias_assignment",
            "field": "name",
            "original": persons[index]["name"],
            "rendered": persons[index]["aliases"][0],
        }
        for index in sorted(alias_person_indices)
    ]
    crimes = list(CrimeType)
    distinct_subjects = min(counts.covert_persons, counts.firs)
    two_spelling_people = set(
        rng.sample(
            range(distinct_subjects),
            min(round(distinct_subjects * 0.08), max(0, counts.firs - distinct_subjects)),
        )
    )
    subject_indices = list(range(distinct_subjects)) + sorted(two_spelling_people)
    remaining_subject_pool = [
        person_index
        for person_index in range(counts.covert_persons)
        if person_index not in two_spelling_people
    ]
    subject_indices.extend(
        remaining_subject_pool[index % len(remaining_subject_pool)]
        for index in range(counts.firs - len(subject_indices))
    )
    rng.shuffle(subject_indices)

    second_spelling_firs: set[int] = set()
    seen_subjects: set[int] = set()
    for fir_index, subject_index in enumerate(subject_indices):
        if subject_index in two_spelling_people and subject_index in seen_subjects:
            second_spelling_firs.add(fir_index)
        seen_subjects.add(subject_index)

    altered_name_firs = set(second_spelling_firs)
    remaining_name_target = max(0, round(counts.firs * 0.15) - len(altered_name_firs))
    name_candidates = [index for index in range(counts.firs) if index not in altered_name_firs]
    altered_name_firs.update(rng.sample(name_candidates, remaining_name_target))
    phone_noise_firs = _sample_indices(rng, counts.firs, 0.10)
    plate_omission_firs = _sample_indices(rng, counts.firs, 0.20)

    for index in range(counts.firs):
        person_index = subject_indices[index]
        person = persons[person_index]
        vehicle = vehicles[index % len(vehicles)]
        noise_kinds: set[str] = set()
        if index in altered_name_firs:
            noise_kinds.add("two_spelling" if index in second_spelling_firs else "name")
        if index in phone_noise_firs:
            noise_kinds.add("phone")
        if index in plate_omission_firs:
            noise_kinds.add("vehicle_plate")
        if person["aliases"] and index not in altered_name_firs:
            noise_kinds.add("alias")
        rendered = render_fir(
            fir_id=f"FIR-2026-{index + 1:04d}",
            incident_date=date(2026, 8, 1) + timedelta(days=index % 30),
            station=STATIONS[index % len(STATIONS)],
            subject_name=person["name"],
            subject_phone=person["phones"][0],
            vehicle_plate=vehicle["plate"],
            crime_type=crimes[index % len(crimes)],
            rng=rng,
            template_index=index % 5,
            noise_kinds=frozenset(noise_kinds),
            alias=person["aliases"][0] if person["aliases"] else None,
            occurrence_area=AREAS[(index * 3 + 1) % len(AREAS)],
            amount_inr=5_000 + (index * 7_919) % 995_000,
        )
        fir_docs.append(rendered.document)
        ner_gold.extend(rendered.spans)
        relations_gold.extend(rendered.relations)
        noise_log.extend(
            {
                "fir_id": rendered.document.fir_id,
                "person_id": person["person_id"],
                **item,
            }
            for item in rendered.noise
        )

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
        package_versions={"schema": "1.0", "generator": "0.3.0"},
        params={
            "profile": profile,
            "seed": seed,
            "covert_topology": "ucinet_seven_networks"
            if profile == "full" and covert_source.exists()
            else "synthetic_fallback",
            **asdict(counts),
        },
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(run_dir / "00_world_persons.jsonl", persons)
    _write_jsonl(
        run_dir / "00_identity_registry.jsonl",
        [
            IdentityRegistryRecord(
                registry_id=f"REG-{index + 1:04d}",
                phones=person["phones"],
                accounts=[person["account"]],
                source_ref=f"00_identity_registry.jsonl#REG-{index + 1:04d}",
            )
            for index, person in enumerate(persons)
        ],
    )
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
    keyplayers, keyplayer_metadata = derive_structural_keyplayers(
        network_edges,
        limit=min(22, counts.covert_persons),
        seed=seed,
    )
    (truth_dir / "keyplayers.json").write_text(
        json.dumps(keyplayers, indent=2) + "\n", encoding="utf-8"
    )
    (truth_dir / "keyplayers_meta.json").write_text(
        json.dumps(keyplayer_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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
