from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from crimenet.nlp.merge import merge_fir_spans
from crimenet.nlp.rules import extract_rule_spans
from crimenet.schema.artifacts import FIRDocument


def _read_firs(path: Path) -> Iterable[FIRDocument]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield FIRDocument.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(f"invalid FIR at {path}:{line_number}") from exc


def _write_jsonl(path: Path, rows: Iterable[object]) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            payload = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def run_rule_stage(input_path: Path, output_dir: Path) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    span_path = output_dir / "02_ner_spans.jsonl"
    mention_path = output_dir / "03_fir_entities.jsonl"
    existing = [path for path in (span_path, mention_path) if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"append-only outputs already exist: {joined}")

    spans = []
    mentions = []
    for fir in _read_firs(input_path):
        fir_spans = extract_rule_spans(fir.fir_id, fir.text)
        result = merge_fir_spans(fir.fir_id, fir.text, fir_spans)
        spans.extend(fir_spans)
        mentions.extend(result.mentions)

    return _write_jsonl(span_path, spans), _write_jsonl(mention_path, mentions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic FIR extraction and merge")
    parser.add_argument("input", type=Path, help="01_fir_docs.jsonl path")
    parser.add_argument("output_dir", type=Path, help="append-only stage output directory")
    args = parser.parse_args()
    span_count, mention_count = run_rule_stage(args.input, args.output_dir)
    print(f"wrote {span_count} spans and {mention_count} mentions to {args.output_dir}")


if __name__ == "__main__":
    main()
