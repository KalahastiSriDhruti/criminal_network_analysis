# Sutra project context

Last updated: 2026-09-14 (Asia/Kolkata)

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
- GitHub `main` includes `bdba7ad` (`Repair bounded OpenNyAI span offsets`), following the nine-type FIR truth expansion and the completed VehicleX C1 baseline.

### Drive bootstrap and datasets

- Created the approved Drive layout for raw/processed datasets, models, runs, truth, artifacts, and logs.
- Copied the VehicleX-to-VeRi simulation archive into the Drive dataset tree.
- VehicleX archive verified as `VeRi_ReID_Simulation.zip`, 628,762,581 bytes, MD5 `a3a73caeabfa46faab4ba5c72b36be5b`.
- UCINET source data was also copied during the Drive bootstrap.
- VeRi-776 access was granted by Xinchen Liu on 2026-09-13 through the official Drive file `VeRi.zip` (`0B0o1ZxGs_oVZWmtFdXpqTGl3WUU`, resource key `0-YIcgC3HmQD7QnvoMpmfczA`). The reply stated no extra restrictions; the request's non-commercial, academic, no-redistribution commitment remains binding. The archive still needs to be copied privately into `datasets/raw/veri_776` and checksum-verified before use.

### Synthetic world (A2)

- Built deterministic run `2026-09-12_r03_syn` from the committed project generator with seed `260903` and profile `full`.
- Manifest-confirmed scale: 1,400 people, 208 covert persons, 240 FIRs, 212,000 calls, 180,000 transactions, 4,800 sightings, and 260 vehicles.
- Uploaded 7 run files and 6 separated truth files to the approved Drive hierarchy.
- The truth folder is intentionally separate from application inputs to prevent evaluation leakage.

### Vehicle Re-ID baseline (C1)

- Completed the reproducible C1 run on a Colab Tesla T4 with `transformers==4.57.6` and CUDA enabled.
- The input was the checksum-verified Drive copy of VehicleX `VeRi_ReID_Simulation.zip`: 628,762,581 bytes, MD5 `a3a73caeabfa46faab4ba5c72b36be5b`.
- VehicleX contained 75,516 images. The deterministic balanced selection used 4,800 images from 1,200 vehicle identities, one image per vehicle-camera pair and at most four cameras per vehicle.
- The frozen zero-training model was `openai/clip-vit-base-patch32`, producing a finite float16 embedding matrix with shape `[4800, 512]`; maximum absolute L2-norm error was `0.00021338463`.
- Measured cross-camera CMC@1 was `0.11479166666666667`: 551 correct queries out of 4,800 eligible queries. This is a VehicleX fallback result, not a VeRi-776 result.
- Reproduced the run from source bundle commit `38aea0a`; bundle SHA-256 was `58f6b3aa8bd4bc890e56891814dc416f1e974d240fb47087cc8d7adf3feb93c5`.
- Uploaded and Drive-verified the append-only artifact folder `artifacts/vehiclex_clip_baseline` (folder ID `1c5PQ8oCe0Kn9Rt5TBjv2llXjZw7wa7Ko`):
  - `vehiclex_clip_baseline_embed.npy` — 4,915,328 bytes, SHA-256 `a311e479f00cb72bc44d83bf47097c734ab0d3490ded490aa761ac49f6d79f97`, Drive file ID `1_Wqy_O-GOd5zGZ7WFAfrAR99dVUSeWv5`.
  - `vehiclex_clip_baseline_ids.json` — 101,174 bytes, SHA-256 `b5fec2df5cca782875f25ef5b9155cfc1f28c12d91a3025c85182bbff7ef127b`, Drive file ID `1sIMsbtzOJ-MWRc3zg2JAUYVe-vBFgBqA`.
  - `vehiclex_clip_baseline_metrics.json` — 340 bytes, SHA-256 `c490378f584bb8bf978be19dfc7394089c372509bffe93c6612eaf974a011824`, Drive file ID `16ScVsEjjurX7JOGRYdwdi-A_AySRD0PU`.

### Validation

- Local suite passes: `PYTHONPATH=src .venv/bin/python -m pytest -q` -> 36 passed. `ruff check --no-cache src tests` and `git diff --check` also pass.
- The latest C1 execution used a Tesla T4 and verified CUDA availability; Colab runtime connections are ephemeral and are not treated as persistent project state.

## In progress

### FIR entity extraction (B1)

- Added a truth-isolated exact-span evaluator under `crimenet.eval` plus `scripts/evaluate_rule_ner.py`; inference packages do not import or read truth data.
- On full run `2026-09-12_r03_syn`, the rule layer scored 408 true positives, 0 false positives, and 24 false negatives over 432 gold PHONE/VEHICLE spans: precision `1.0000`, recall `0.9444`, micro-F1 `0.9714`.
- Every false negative is a deliberately digit-dropped phone number from the seeded noise plan; VEHICLE extraction had no false positives or false negatives.
- Executed the append-only CPU B1 rule stage against all 240 FIRs in `2026-09-12_r03_syn`. It wrote 678 validated candidates to `02_ner_spans.jsonl` and 678 merged, source-linked mentions to `03_fir_entities.jsonl` inside the canonical run directory.
- The B1 artifact SHA-256 values are `27b2ff4e4e2700a9f3bb466f06924cdcdc5f76bfdad71f4d77868ec1d4bd65c9` for `02_ner_spans.jsonl` and `9679aca2d45a7addc2689c02dfcd52fc7435a7642d331c1de9a6f76fb5f05247` for `03_fir_entities.jsonl`.
- Prepared `B1_ner_batch.ipynb` with immutable run `2026-09-12_r03_syn` selected and the Colab legal-NER dependency pinned to `opennyai==0.0.14` through the project extras. Because the GitHub repository is private, the current source bundle must be uploaded to a fresh Colab runtime before running the notebook. The bundle built from commit `bdba7ad` has SHA-256 `e7df67900a3abe30894c9645893f6d8543463712cce2169b0daa36e2a7545707`.
- Verified a compatible Colab stack on Python 3.13: spaCy `3.8.16`, `spacy-transformers==1.3.9`, `spacy-curated-transformers==0.3.1`, Transformers `4.49.0`, and the official `en_legal_ner_trf` 3.2.0 model. A CUDA probe on the T4 successfully returned legal entities.
- The full InLegalNER pass processed all 240 FIRs in about 18 seconds. Two upstream compatibility defects were identified and repaired in repository code: empty judgment splits now produce an empty spaCy `Doc`, and sentence boundaries are added before OpenNyAI's sentence-level postprocessing.
- OpenNyAI title-cases uppercase preamble text before inference. It also produced an observed malformed span for `FIR-2026-0006`: offsets `338:351` covered source `Lavanya D’Ali` while the model reported `Lavanya DAlia`. Commit `bdba7ad` adds a bounded repair that accepts only a unique, exact-normalised match within two characters of the reported boundaries, restores the exact source substring, and still rejects unrelated fuzzy matches. A regression test reproduces the observed apostrophe loss and one-character truncation. The 240-FIR merge/upload must be rerun with that commit, so no combined B1 result is claimed yet and no partial B1 files were uploaded.
- This measured score covers PHONE and VEHICLE only. The current generated gold does not label AMOUNT or SECTION/PROVISION, so the project must not claim that the full four-type rule-layer gate has been measured yet.

### Nine-type FIR truth (next immutable world)

- Audited `2026-09-12_r03_syn` before starting B2 and found that its gold contains only PERSON, PHONE, and VEHICLE. Training a claimed nine-type model on that run would be invalid.
- Extended the FIR renderer to emit exact spans for the planned nine types: PERSON, ORGANISATION, LOCATION, DATE, STATUTE, PHONE, VEHICLE, AMOUNT, and PROVISION. The old `r03` artifacts remain frozen; the next full generation is assigned `2026-09-12_r04_syn` with generator version `0.2.0`.
- A deterministic smoke run produced all nine labels. Its four-type rule layer measured precision `1.0000`, recall `0.9787`, and micro-F1 `0.9892` across PHONE, VEHICLE, AMOUNT, and PROVISION; the two misses were deliberately digit-dropped invalid phone strings.

## Next actions

1. Reconnect Colab, rerun the repaired 240-FIR InLegalNER merge, verify the two combined B1 artifacts, and upload them once to the immutable Drive run.
2. Copy the newly granted official `VeRi.zip` privately into `datasets/raw/veri_776`, record its size/checksum, inspect its license/readme, and start the VeRi-776 baseline without redistributing it.
3. Commit the nine-type renderer, generate/upload immutable full run `2026-09-12_r04_syn`, and use it for the B2 fine-tune and complete nine-type evaluation rather than mislabelling the three-type `r03` truth.
4. Integrate the ordered C1 vehicle embeddings and image IDs into the graph/vision ingestion stage without treating the VehicleX identity labels as real case identities.
5. Continue through graph construction, analytics, API integration, and the production UI in the order defined by `sutra-build-plan.html`.

## Operating rules and decisions

- Keep project code and local documentation in the canonical Sutra folder.
- Store large datasets, generated runs, truth data, model artifacts, and training outputs in the approved Drive tree rather than Git.
- Preserve append-only/checksum-protected behavior for Drive artifacts; do not silently overwrite differing files.
- Record measured results only after a successful run. Do not present planned or placeholder metrics as achieved results.
- Treat notebook scratch edits and Colab session files as transient; only committed repository files are canonical source.
