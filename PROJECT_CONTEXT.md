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
- GitHub `main` includes `5620657` (`Add VeRi Colab orchestration`), including the official VeRi baseline pipeline, bounded OpenNyAI span repair, nine-type FIR truth expansion, and completed VehicleX C1 baseline.

### Drive bootstrap and datasets

- Created the approved Drive layout for raw/processed datasets, models, runs, truth, artifacts, and logs.
- Copied the VehicleX-to-VeRi simulation archive into the Drive dataset tree.
- VehicleX archive verified as `VeRi_ReID_Simulation.zip`, 628,762,581 bytes, MD5 `a3a73caeabfa46faab4ba5c72b36be5b`.
- UCINET source data was also copied during the Drive bootstrap.
- VeRi-776 access was granted by Xinchen Liu on 2026-09-13 through the official Drive file `VeRi.zip` (`0B0o1ZxGs_oVZWmtFdXpqTGl3WUU`, resource key `0-YIcgC3HmQD7QnvoMpmfczA`). The reply stated no extra restrictions; the request's non-commercial, academic, no-redistribution commitment remains binding.
- Copied that official archive server-side into the private project folder `datasets/raw/veri_776` (folder ID `14drokrDZHJH5xxdrrUnYlOzukjW5cOX5`). The copy is `VeRi.zip`, 991,444,158 bytes, MD5 `3ea10500a1b0190dcad2d6b2602910b4`, Drive file ID `1WFe5Cx1ic3T0zgGDl5PWEErcrxYkstNs`; its size and checksum exactly match the official source.
- Downloaded and checksum-verified the private copy inside Colab and inspected the archive without redistributing it: 51,054 entries under `VeRi/`, with the official `image_train`, `image_test`, `image_query` layout and the included `VeRi/ReadMe.txt`.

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

### FIR entity extraction (B1)

- Completed the full OpenNyAI InLegalNER pass over all 240 FIRs on a Colab Tesla T4, then merged it with the checksum-preserved rule layer.
- The final output contains 1,565 validated spans: 887 from InLegalNER and 678 from the rule extractor.
- The merge produced 1,341 source-linked mentions: DATE 240, ORGANISATION 211, PERSON 230, PHONE 216, PROVISION 252, and VEHICLE 192.
- Uploaded and Drive-verified the append-only artifacts under run `2026-09-12_r03_syn`:
  - `02_ner_spans.jsonl` — 193,941 bytes, MD5 `5b3e89076e395c6362323de60eebb62e`, SHA-256 `e7e69f400aa1b5d6af0cf0d6a44e894146c2578c52386a417f98786f6ca5e0e6`, Drive file ID `1y7y-_UwOf2qaeh2s_NmXv6lHnOoZwSQm`.
  - `03_fir_entities.jsonl` — 306,559 bytes, MD5 `25d8ee1a65012958972c4f56c373fc1d`, SHA-256 `10e4f9daa2dfa080deb61b66aab1691d9ca7f4ea5d0b182034733794b8d308d5`, Drive file ID `13J6vaDmjsutw69bdiiRmzbvjO15_klEL`.
- The run exposed two compatibility issues, both fixed in canonical code: OpenNyAI span-offset repair is bounded to a unique nearby exact-normalised source match, and the summary now treats the Pydantic-serialised extractor as a string rather than an enum (`9b416e8`).
- The earlier rule-only evaluation remains 408 TP, 0 FP, and 24 FN over 432 PHONE/VEHICLE gold spans: precision `1.0000`, recall `0.9444`, micro-F1 `0.9714`. This score does not claim evaluation coverage for the other entity types.

### Validation

- Local suite passes: `PYTHONPATH=src .venv/bin/python -m pytest -q` -> 38 passed. `ruff check --no-cache src tests scripts/run_b1_colab.py scripts/run_vehicle_reid.py scripts/run_veri_reid.py scripts/run_veri_colab.py scripts/upload_world_colab.py` and `git diff --check` also pass.
- The latest C1 execution used a Tesla T4 and verified CUDA availability; Colab runtime connections are ephemeral and are not treated as persistent project state.

## In progress

### Official VeRi-776 baseline

- Added a strict parser for the official `vehicle_camera_timestamp_frame` filenames and an official query/gallery evaluator that reports mAP and CMC@1 while excluding same-identity, same-camera gallery images.
- Extracted the shared frozen CLIP embedding routine so the measured VehicleX baseline and the official VeRi run use the same 512-dimensional, L2-normalised float16 contract.
- Added append-only runner `scripts/run_veri_reid.py`, end-to-end Colab orchestrator `scripts/run_veri_colab.py`, and reproducible notebook `notebooks/C1_veri776_baseline.ipynb`. They checksum-verify the private archive, evaluate the full official query/test split, and upload derived embeddings plus metrics without uploading source images.
- Colab reclaimed the first T4 immediately after archive inspection. A fresh T4 was then allocated and source bundle `sutra-colab-source-e39b0e8.zip` (SHA-256 `ddd6fe2c468a90eaaa87bdc93014484e487e46d47c3070a09c01f37d78de93dc`) was staged for the official run. No VeRi-776 metric is claimed until the prepared runner completes.

### Nine-type FIR truth (next immutable world)

- Audited `2026-09-12_r03_syn` before starting B2 and found that its gold contains only PERSON, PHONE, and VEHICLE. Training a claimed nine-type model on that run would be invalid.
- Extended the FIR renderer to emit exact spans for the planned nine types: PERSON, ORGANISATION, LOCATION, DATE, STATUTE, PHONE, VEHICLE, AMOUNT, and PROVISION. The old `r03` artifacts remain frozen; the next full generation is assigned `2026-09-12_r04_syn` with generator version `0.2.0`.
- A deterministic smoke run produced all nine labels. Its four-type rule layer measured precision `1.0000`, recall `0.9787`, and micro-F1 `0.9892` across PHONE, VEHICLE, AMOUNT, and PROVISION; the two misses were deliberately digit-dropped invalid phone strings.
- Generated and checksum-verified immutable full run `2026-09-12_r04_syn` locally from commit `5620657` with seed `260903` and generator `0.2.0`. It preserves the full scale of 1,400 people, 240 FIRs, 212,000 calls, 180,000 transactions, 4,800 sightings, and 260 vehicles.
- Its isolated gold contains 2,142 exact spans across all nine types: AMOUNT 240, DATE 240, LOCATION 240, ORGANISATION 240, PERSON 240, PHONE 240, PROVISION 270, STATUTE 240, and VEHICLE 192. It also contains 240 relation rows, 5,822 truth edges, and 302 explicit noise-log rows.
- Prepared checksum-verifying Colab uploader `scripts/upload_world_colab.py` plus staged bundle `sutra-r04-world.zip` (2,664,511 bytes, SHA-256 `b4af8a2ff5dfcd1127341e8ddcaa9a0562441f5393ed863ec9e695cb0ecae082`) for the separated append-only Drive upload.

## Next actions

1. Run `notebooks/C1_veri776_baseline.ipynb` on the next available T4, verify its official-split mAP/CMC@1 artifacts, and upload them to the private append-only Drive artifact folder.
2. Upload the checksum-verified immutable `2026-09-12_r04_syn` run and separated truth folder to Drive, then use it for the B2 fine-tune and complete nine-type evaluation rather than mislabelling the three-type `r03` truth.
3. Integrate the completed B1 mentions and ordered C1 vehicle embeddings into graph/vision ingestion without treating VehicleX identity labels as real case identities.
4. Continue through graph construction, analytics, API integration, and the production UI in the order defined by `sutra-build-plan.html`.

## Operating rules and decisions

- Keep project code and local documentation in the canonical Sutra folder.
- Store large datasets, generated runs, truth data, model artifacts, and training outputs in the approved Drive tree rather than Git.
- Preserve append-only/checksum-protected behavior for Drive artifacts; do not silently overwrite differing files.
- Record measured results only after a successful run. Do not present planned or placeholder metrics as achieved results.
- Treat notebook scratch edits and Colab session files as transient; only committed repository files are canonical source.
