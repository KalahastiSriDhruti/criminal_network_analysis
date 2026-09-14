from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import google.auth
import spacy
import torch
from googleapiclient.discovery import build
from opennyai import Pipeline
from opennyai.ner.InLegalNER import entity_recognizer_utils
from opennyai.utils import Data

from crimenet.dataops.google_drive import download_file, find_child, upload_file
from crimenet.nlp.inlegal import spans_from_opennyai_result
from crimenet.nlp.merge import merge_fir_spans
from crimenet.nlp.rules import extract_rule_spans
from crimenet.schema.artifacts import FIRDocument

ROOT_ID = "1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ"
RUN_ID = "2026-09-12_r03_syn"
WORK_ROOT = Path("/content/sutra_b1")


def _install_opennyai_compatibility() -> None:
    """Repair empty sentence batches produced by short FIR-style documents.

    OpenNyAI's legal model was built for judgments with a non-empty judgment section.
    Its sentence helper passes an empty list to ``Doc.from_docs`` when its preamble
    heuristic consumes the whole input, which returns ``None`` and later crashes the
    batch. An empty spaCy ``Doc`` preserves the source offsets and intended semantics.
    """

    def sentence_docs_allow_empty(doc_judgment, nlp_judgment):
        sentences = [sentence.text for sentence in doc_judgment.sents]
        if not sentences:
            return nlp_judgment("")
        return spacy.tokens.Doc.from_docs(list(nlp_judgment.pipe(sentences)))

    entity_recognizer_utils.get_sentence_docs = sentence_docs_allow_empty


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl(path: Path, records: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"append-only local output already exists: {path}")
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("B1 requires the selected Colab GPU runtime")

    credentials, _ = google.auth.default()
    drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs = find_child(drive, parent_id=ROOT_ID, name="runs")
    if not runs:
        raise RuntimeError("Drive layout is missing; run A0_drive_bootstrap first")
    run_folder = find_child(drive, parent_id=runs["id"], name=RUN_ID)
    if not run_folder:
        raise FileNotFoundError(f"Drive run not found: {RUN_ID}")
    fir_remote = find_child(drive, parent_id=run_folder["id"], name="01_fir_docs.jsonl")
    if not fir_remote:
        raise FileNotFoundError(f"01_fir_docs.jsonl missing from Drive run {RUN_ID}")

    work = WORK_ROOT / RUN_ID
    work.mkdir(parents=True, exist_ok=True)
    fir_path = work / "01_fir_docs.jsonl"
    if not fir_path.exists():
        download_file(drive, file_id=fir_remote["id"], target_path=fir_path)
    firs = [
        FIRDocument.model_validate_json(line)
        for line in fir_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    _install_opennyai_compatibility()
    data = Data(
        [fir.text for fir in firs],
        file_ids=[fir.fir_id for fir in firs],
        preprocessing_nlp_model="en_core_web_sm",
        use_gpu=True,
        verbose=False,
    )
    pipeline = Pipeline(
        components=["NER"],
        use_gpu=True,
        verbose=False,
        ner_model_name="en_legal_ner_trf",
        ner_do_sentence_level=True,
        ner_do_postprocess=True,
    )
    legal_nlp = pipeline.__ner_extractor__.nlp
    if not legal_nlp.has_pipe("parser") and not legal_nlp.has_pipe("senter"):
        legal_nlp.add_pipe("sentencizer", before="ner")

    model_results = pipeline(data)
    results_by_id = {result["id"]: result for result in model_results}
    missing = [fir.fir_id for fir in firs if fir.fir_id not in results_by_id]
    if missing:
        raise RuntimeError(f"OpenNyAI returned no result for: {missing[:5]}")

    all_spans = []
    all_mentions = []
    for fir in firs:
        model_spans = spans_from_opennyai_result(
            fir.fir_id,
            fir.text,
            results_by_id[fir.fir_id],
            default_score=0.5,
        )
        spans = model_spans + extract_rule_spans(fir.fir_id, fir.text)
        merged = merge_fir_spans(fir.fir_id, fir.text, spans)
        all_spans.extend(spans)
        all_mentions.extend(merged.mentions)

    span_path = work / "02_ner_spans.jsonl"
    mention_path = work / "03_fir_entities.jsonl"
    _jsonl(
        span_path,
        [span.model_dump(mode="json") for span in all_spans],
    )
    _jsonl(
        mention_path,
        [mention.model_dump(mode="json") for mention in all_mentions],
    )

    # Check all append-only targets before starting either upload.
    for path in (span_path, mention_path):
        existing = find_child(drive, parent_id=run_folder["id"], name=path.name)
        if existing:
            raise FileExistsError(
                f"Drive target already exists; verify it before retrying: {path.name}"
            )

    uploaded = [
        upload_file(drive, local_path=span_path, target_parent_id=run_folder["id"]),
        upload_file(drive, local_path=mention_path, target_parent_id=run_folder["id"]),
    ]
    summary = {
        "run_id": RUN_ID,
        "cuda": True,
        "fir_count": len(firs),
        "span_count": len(all_spans),
        "spans_by_extractor": dict(Counter(span.extractor.value for span in all_spans)),
        "mention_count": len(all_mentions),
        "mentions_by_type": dict(Counter(mention.type for mention in all_mentions)),
        "sha256": {
            span_path.name: _sha256(span_path),
            mention_path.name: _sha256(mention_path),
        },
        "drive": [
            {
                "id": item["id"],
                "name": item["name"],
                "size": int(item["size"]),
                "md5": item["md5Checksum"],
                "url": item.get("webViewLink"),
            }
            for item in uploaded
        ],
    }
    print("B1_COMPLETE", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
