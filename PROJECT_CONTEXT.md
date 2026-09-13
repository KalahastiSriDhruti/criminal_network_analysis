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
- The latest previously pushed implementation commit is `09c45b7` (`Add VehicleX zero-training ReID baseline`).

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

- Local suite passes: `PYTHONPATH=src .venv/bin/pytest -q` -> 30 passed.
- Colab is connected to a Tesla T4 and CUDA is available.

## In progress

### Vehicle Re-ID baseline (C1)

- VehicleX downloaded from the approved Drive location and extracted in the current Colab runtime.
- Archive contains 75,516 images.
- Balanced selection produced 4,800 images covering 1,200 vehicle identities, with one image per vehicle-camera pair and at most four cameras per vehicle.
- OpenAI CLIP ViT-B/32 weights were downloaded in Colab; this is a frozen zero-training baseline that produces the required 512-dimensional embeddings.
- A real parser bug was found: VehicleX vehicle IDs are five digits (for example `00001_c001_1.jpg`), while the implementation accepted four. The local parser and tests now use the published five-digit format, and all 30 tests pass.
- Colab's newer `transformers` version returns `get_image_features` in a result wrapper rather than directly as a tensor. The C1 notebook now calls CLIP's vision encoder and projection layer explicitly, preserving the intended 512-dimensional embedding protocol across Transformers API versions.

## Next actions

1. Finish the CLIP API compatibility shim and resume C1 embedding on the T4.
2. Compute cross-camera CMC@1 and validate the `[N, 512]`, finite, L2-normalised artifact contract.
3. Upload the float16 embedding matrix, ordered image IDs, and metrics JSON to Drive under `artifacts/vehiclex_clip_baseline`.
4. Commit and push the five-digit VehicleX parser correction and its regression tests.
5. Run the B1 FIR NER batch, merge model spans with deterministic rules, and store NLP artifacts in Drive.
6. Continue through graph construction, analytics, API integration, and the production UI in the order defined by `sutra-build-plan.html`.
7. Replace or supplement the VehicleX baseline with VeRi-776 when access is granted; do not claim VeRi-776 results before the dataset is actually available and evaluated.

## Operating rules and decisions

- Keep project code and local documentation in the canonical Sutra folder.
- Store large datasets, generated runs, truth data, model artifacts, and training outputs in the approved Drive tree rather than Git.
- Preserve append-only/checksum-protected behavior for Drive artifacts; do not silently overwrite differing files.
- Record measured results only after a successful run. Do not present planned or placeholder metrics as achieved results.
- Treat notebook scratch edits and Colab session files as transient; only committed repository files are canonical source.
