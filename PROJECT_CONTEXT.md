# Sutra project context

Last updated: 2026-09-13 (Asia/Kolkata)

## Purpose

This is the living handoff file for the Sutra criminal-network-analysis project. Update it after each significant build, dataset, model, evaluation, or deployment milestone. The detailed product and delivery requirements remain in `sutra-build-plan.html`; this file records what has actually happened.

## Canonical locations

- Local project: `/Users/seemalanaveenyadav/Desktop/SIH/sutra`
- GitHub repository: `https://github.com/KalahastiSriDhruti/criminal_network_analysis.git`
- Approved Google Drive project folder ID: `1ltT6SE1Zscslh4vGJw-K2ww-KKH9auFJ`
- Colab accelerator: Tesla T4

## Completed and verified

### Repository and prototype

- The project source, tests, notebooks, manifests, static prototype, and Sites configuration live inside the canonical local project folder.
- `.openai/hosting.json` only tells the preview/hosting system to serve the compiled static site from `dist`; it is infrastructure configuration, not the project implementation or project plan.
- GitHub `main` includes `2f412bc` (`Add exact-span NER evaluation`) and `88ff70a` (`Add reproducible VehicleX ReID runner`), following the five-digit VehicleX and Transformers compatibility fixes.

### Drive bootstrap and datasets

- Created the approved Drive layout for raw/processed datasets, models, runs, truth, artifacts, and logs.
- Copied the VehicleX-to-VeRi simulation archive into the Drive dataset tree.
- VehicleX archive verified as `VeRi_ReID_Simulation.zip`, 628,762,581 bytes, MD5 `a3a73caeabfa46faab4ba5c72b36be5b`.
- UCINET source data was also copied during the Drive bootstrap.
- VeRi-776 access remains pending; VehicleX is the explicitly documented fallback so development does not stop.

### Synthetic world (A2)

- Built deterministic run `2026-09-12_r03_syn` from the committed project generator with seed `260903` and profile `full`.
- Manifest-confirmed scale: 1,400 people, 208 covert persons, 240 FIRs, 212,000 calls, 180,000 transactions, 4,800 sightings, and 260 vehicles.
- Uploaded 7 run files and 6 separated truth files to the approved Drive hierarchy.
- The truth folder is intentionally separate from application inputs to prevent evaluation leakage.

### Validation

- Local suite passes: `PYTHONPATH=src .venv/bin/pytest -q` -> 33 passed.
- Colab is connected to a Tesla T4 and CUDA is available.

## In progress

### Vehicle Re-ID baseline (C1)

- VehicleX downloaded from the approved Drive location and extracted in the current Colab runtime.
- Archive contains 75,516 images.
- Balanced selection produced 4,800 images covering 1,200 vehicle identities, with one image per vehicle-camera pair and at most four cameras per vehicle.
- OpenAI CLIP ViT-B/32 weights were downloaded in Colab; this is a frozen zero-training baseline that produces the required 512-dimensional embeddings.
- A real parser bug was found: VehicleX vehicle IDs are five digits (for example `00001_c001_1.jpg`), while the implementation accepted four. The local parser and tests now use the published five-digit format.
- Colab's newer `transformers` version returns `get_image_features` in a result wrapper rather than directly as a tensor. The C1 notebook now calls CLIP's vision encoder and projection layer explicitly, preserving the intended 512-dimensional embedding protocol across Transformers API versions.
- A reusable `scripts/run_vehicle_reid.py` runner now owns archive extraction, balanced selection, CLIP embedding, artifact validation, cross-camera CMC@1, and append-only output writing; the notebook no longer needs scratch-only logic to be reproducible.
- Refactored `C1_reid_embed.ipynb` to invoke that runner directly, verify the cached VehicleX archive by size and MD5, reuse an already-extracted image tree after a partial session, and validate the saved float16 `[N, 512]` matrix before any Drive upload.
- Prepared ignored Colab source bundle `sutra-colab-source-2f412bc.zip` (322 KB, SHA-256 `8046f40500e4df59a9c96707f785d8ad4d2cb1b80e5aadeac23987c27f145571`) inside the canonical project folder for the next T4 session.

### FIR entity extraction (B1)

- Added a truth-isolated exact-span evaluator under `crimenet.eval` plus `scripts/evaluate_rule_ner.py`; inference packages do not import or read truth data.
- On full run `2026-09-12_r03_syn`, the rule layer scored 408 true positives, 0 false positives, and 24 false negatives over 432 gold PHONE/VEHICLE spans: precision `1.0000`, recall `0.9444`, micro-F1 `0.9714`.
- Every false negative is a deliberately digit-dropped phone number from the seeded noise plan; VEHICLE extraction had no false positives or false negatives.
- Executed the append-only CPU B1 rule stage against all 240 FIRs in `2026-09-12_r03_syn`. It wrote 678 validated candidates to `02_ner_spans.jsonl` and 678 merged, source-linked mentions to `03_fir_entities.jsonl` inside the canonical run directory.
- The B1 artifact SHA-256 values are `27b2ff4e4e2700a9f3bb466f06924cdcdc5f76bfdad71f4d77868ec1d4bd65c9` for `02_ner_spans.jsonl` and `9679aca2d45a7addc2689c02dfcd52fc7435a7642d331c1de9a6f76fb5f05247` for `03_fir_entities.jsonl`.
- Prepared `B1_ner_batch.ipynb` to run without manual edits by selecting immutable run `2026-09-12_r03_syn` and pinning the Colab legal-NER dependency to `opennyai==0.0.14` through the project extras.
- This measured score covers PHONE and VEHICLE only. The current generated gold does not label AMOUNT or SECTION/PROVISION, so the project must not claim that the full four-type rule-layer gate has been measured yet.

## Next actions

1. Resume C1 embedding on the T4 from the reusable repository runner when the Colab tab is available.
2. Compute cross-camera CMC@1 and validate the `[N, 512]`, finite, L2-normalised artifact contract.
3. Upload the float16 embedding matrix, ordered image IDs, and metrics JSON to Drive under `artifacts/vehiclex_clip_baseline`.
4. Upload the completed CPU B1 artifacts, then run InLegalNER in sentence mode, merge those model spans with the deterministic candidates, and store the combined NLP artifacts in Drive.
5. Continue through graph construction, analytics, API integration, and the production UI in the order defined by `sutra-build-plan.html`.
6. Replace or supplement the VehicleX baseline with VeRi-776 when access is granted; do not claim VeRi-776 results before the dataset is actually available and evaluated.

## Operating rules and decisions

- Keep project code and local documentation in the canonical Sutra folder.
- Store large datasets, generated runs, truth data, model artifacts, and training outputs in the approved Drive tree rather than Git.
- Preserve append-only/checksum-protected behavior for Drive artifacts; do not silently overwrite differing files.
- Record measured results only after a successful run. Do not present planned or placeholder metrics as achieved results.
- Treat notebook scratch edits and Colab session files as transient; only committed repository files are canonical source.
