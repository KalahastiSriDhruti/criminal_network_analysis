from __future__ import annotations

import argparse
import json
from pathlib import Path

from crimenet.eval.ner import exact_span_prf
from crimenet.nlp.rules import extract_rule_spans
from crimenet.schema.artifacts import FIRDocument, NERSpan


def _read_jsonl(
    path: Path, model: type[FIRDocument | NERSpan]
) -> list[FIRDocument] | list[NERSpan]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"invalid row at {path}:{line_number}") from exc
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic FIR spans against separated gold")
    parser.add_argument("fir_documents", type=Path, help="01_fir_docs.jsonl path")
    parser.add_argument("gold_spans", type=Path, help="truth/ner_gold.jsonl path")
    parser.add_argument(
        "--labels", nargs="+", default=["PHONE", "VEHICLE"], help="gold-covered labels to score"
    )
    parser.add_argument("--output", type=Path, help="new append-only metrics JSON path")
    args = parser.parse_args()

    firs = _read_jsonl(args.fir_documents, FIRDocument)
    gold = _read_jsonl(args.gold_spans, NERSpan)
    predicted = [span for fir in firs for span in extract_rule_spans(fir.fir_id, fir.text)]
    labels = sorted({label.strip().upper() for label in args.labels})
    result = exact_span_prf(predicted, gold, labels=labels)
    payload = {
        "evaluation": "micro exact-span PRF",
        "labels": labels,
        "metrics": result.as_dict(),
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
