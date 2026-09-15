from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from crimenet.eval.ner import exact_span_prf
from crimenet.nlp.token_classification import (
    BIO_LABELS,
    FIR_ENTITY_LABELS,
    align_bio_labels,
    decode_bio_predictions,
    stratified_fir_split,
    validate_gold_spans,
)
from crimenet.schema.artifacts import FIRDocument, NERSpan


def read_jsonl(path: Path, model: type[FIRDocument | NERSpan]) -> list[Any]:
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class WindowDataset:
    def __init__(self, rows: list[dict[str, list[int]]], metadata: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.metadata = metadata

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.rows[index]


def build_windows(
    *,
    fir_ids: tuple[str, ...],
    documents: dict[str, FIRDocument],
    gold: dict[str, tuple[NERSpan, ...]],
    tokenizer: Any,
    max_length: int,
    stride: int,
) -> WindowDataset:
    label_to_id = {label: index for index, label in enumerate(BIO_LABELS)}
    rows: list[dict[str, list[int]]] = []
    metadata: list[dict[str, Any]] = []
    for fir_id in fir_ids:
        encoded = tokenizer(
            documents[fir_id].text,
            max_length=max_length,
            stride=stride,
            truncation=True,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
        )
        for index, offsets in enumerate(encoded["offset_mapping"]):
            pairs = [tuple(pair) for pair in offsets]
            row = {
                key: encoded[key][index]
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in encoded
            }
            row["labels"] = align_bio_labels(
                pairs,
                gold[fir_id],
                label_to_id=label_to_id,
            )
            rows.append(row)
            metadata.append({"fir_id": fir_id, "offsets": pairs})
    return WindowDataset(rows, metadata)


def predict_spans(
    *,
    trainer: Any,
    dataset: WindowDataset,
    documents: dict[str, FIRDocument],
) -> list[NERSpan]:
    raw = trainer.predict(dataset).predictions
    if isinstance(raw, tuple):
        raw = raw[0]
    collected: dict[str, dict[tuple[int, int], list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for window_logits, metadata in zip(raw, dataset.metadata, strict=True):
        fir_id = metadata["fir_id"]
        for logits, offset in zip(window_logits, metadata["offsets"], strict=True):
            start, end = offset
            if start != end:
                collected[fir_id][(start, end)].append(np.asarray(logits))

    id_to_label = {index: label for index, label in enumerate(BIO_LABELS)}
    spans: list[NERSpan] = []
    for fir_id in sorted(collected):
        averaged = {
            offset: np.mean(values, axis=0) for offset, values in collected[fir_id].items()
        }
        spans.extend(
            decode_bio_predictions(
                fir_id=fir_id,
                text=documents[fir_id].text,
                token_predictions=averaged,
                id_to_label=id_to_label,
            )
        )
    return spans


def write_jsonl(path: Path, values: list[NERSpan]) -> None:
    path.write_text(
        "".join(value.model_dump_json() + "\n" for value in values),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune InLegalBERT on nine-type FIR NER")
    parser.add_argument("documents", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="law-ai/InLegalBERT")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=260903)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"append-only output exists: {args.output}")
    if args.stride >= args.max_length:
        raise ValueError("stride must be smaller than max length")
    args.output.mkdir(parents=True)

    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    set_seed(args.seed)
    documents_list = read_jsonl(args.documents, FIRDocument)
    documents = {document.fir_id: document for document in documents_list}
    if len(documents) != len(documents_list):
        raise ValueError("duplicate FIR documents")
    gold_list = read_jsonl(args.gold, NERSpan)
    gold = validate_gold_spans(documents, gold_list)
    split = stratified_fir_split(documents_list, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("a fast tokenizer is required for exact character offsets")
    datasets = {
        name: build_windows(
            fir_ids=fir_ids,
            documents=documents,
            gold=gold,
            tokenizer=tokenizer,
            max_length=args.max_length,
            stride=args.stride,
        )
        for name, fir_ids in split.as_dict().items()
    }
    label_to_id = {label: index for index, label in enumerate(BIO_LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(BIO_LABELS),
        label2id=label_to_id,
        id2label=id_to_label,
    )
    model_dir = args.output / "model"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output / "checkpoints"),
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            save_strategy="epoch",
            save_total_limit=1,
            logging_steps=10,
            report_to="none",
            fp16=torch.cuda.is_available(),
            seed=args.seed,
            data_seed=args.seed,
        ),
        train_dataset=datasets["train"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
    )
    train_result = trainer.train()
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)

    metrics: dict[str, Any] = {}
    for name in ("validation", "test"):
        predictions = predict_spans(
            trainer=trainer,
            dataset=datasets[name],
            documents=documents,
        )
        write_jsonl(args.output / f"{name}_predictions.jsonl", predictions)
        expected = [span for fir_id in split.as_dict()[name] for span in gold[fir_id]]
        metrics[name] = exact_span_prf(
            predictions,
            expected,
            labels=FIR_ENTITY_LABELS,
        ).as_dict()

    result = {
        "contract": "nine-type BIO exact-character-span evaluation",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "documents_sha256": sha256(args.documents),
        "gold_sha256": sha256(args.gold),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "model": args.model,
            "seed": args.seed,
            "stride": args.stride,
        },
        "labels": FIR_ENTITY_LABELS,
        "metrics": metrics,
        "split_counts": {name: len(values) for name, values in split.as_dict().items()},
        "train": train_result.metrics,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "splits.json").write_text(
        json.dumps(split.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("ENTITY_FINETUNE_COMPLETE", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
