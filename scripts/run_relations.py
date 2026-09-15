from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from crimenet.nlp.relations import extract_fir_relations
from crimenet.schema.artifacts import FIRDocument, FIRMention


def _read(path: Path, model: type) -> list:
    return [
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract explicit FIR entity relations")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    target = run_dir / "03b_fir_relations.jsonl"
    if target.exists():
        raise FileExistsError(f"append-only relation output already exists: {target}")
    firs = _read(run_dir / "01_fir_docs.jsonl", FIRDocument)
    mentions_by_fir: dict[str, list[FIRMention]] = defaultdict(list)
    for mention in _read(run_dir / "03_fir_entities.jsonl", FIRMention):
        mentions_by_fir[mention.fir_id].append(mention)
    relations = [
        relation
        for fir in firs
        for relation in extract_fir_relations(
            fir.fir_id,
            fir.text,
            mentions_by_fir[fir.fir_id],
        )
    ]
    target.write_text(
        "".join(
            json.dumps(relation.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
            + "\n"
            for relation in relations
        ),
        encoding="utf-8",
    )
    print(
        "P2_RELATIONS_COMPLETE",
        json.dumps({"fir_count": len(firs), "relation_count": len(relations)}, sort_keys=True),
    )


if __name__ == "__main__":
    main()
