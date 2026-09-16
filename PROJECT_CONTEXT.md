# Sutra project context

Last updated: 2026-09-16 (Asia/Kolkata)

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
- GitHub `main` is synchronized through the CPU-local P4, P5, P6, ledger, expanded audited API, and live dashboard milestones, including `fb44e51` (`Implement explainable entity resolution`), `ee01ea4` (`Build typed graph artifacts`), `e6d9663` (`Add graph analytics and anomaly detectors`), `58a456c` (`Assemble corroborated risk evidence`), `821f93e` (`Serve audited artifact API and ledger`), `6e797f2` (`Complete audited investigation API routes`), and `8bd8e06` (`Connect dashboard to live Sutra artifacts`).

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
- Audited `r03` before B2 and found that its gold covered only PERSON, PHONE, and VEHICLE, so it is not used to claim a nine-type model.
- Extended the FIR renderer to emit exact spans for PERSON, ORGANISATION, LOCATION, DATE, STATUTE, PHONE, VEHICLE, AMOUNT, and PROVISION, while leaving `r03` frozen.
- Generated and checksum-verified immutable full run `2026-09-12_r04_syn` from commit `5620657`, seed `260903`, and generator `0.2.0`. It preserves the full scale above and contains 2,142 gold spans: AMOUNT 240, DATE 240, LOCATION 240, ORGANISATION 240, PERSON 240, PHONE 240, PROVISION 270, STATUTE 240, and VEHICLE 192. It also contains 240 relation rows, 5,822 truth edges, and 302 explicit noise-log rows.
- Uploaded all 7 run artifacts and 6 separated truth artifacts for `r04` to the approved Drive tree on 2026-09-15. The uploaded source bundle SHA-256 was `b4af8a2ff5dfcd1127341e8ddcaa9a0562441f5393ed863ec9e695cb0ecae082`.
- Drive-verified `r04` run artifacts:
  - `00_world_persons.jsonl` — 276,809 bytes, MD5 `430a1020dbeb104c82007b0eb3030e87`, file ID `1v7YnU0ZvrJ-xO5eTZspS5lSmNszDlYVU`.
  - `01_fir_docs.jsonl` — 238,276 bytes, MD5 `d8a33637a95b7c39f81dfab8b1186c0f`, file ID `13ElManEiN71j3_7zX-FNWJBw4R_XTwdR`.
  - `04_cdr_calls.parquet` — 3,210,403 bytes, MD5 `fbff01e9e2340b49c15e0df49fc0bb78`, file ID `17f_hM9XYOqYu13g3JZANu6CJWi7jm6fB`.
  - `05_txn_edges.parquet` — 2,911,626 bytes, MD5 `ec4286e6d2fb1b46c3f9ffd08dd48b49`, file ID `1-Tnp1UlPlyjyET4XeU4NfQ1Z_Ws-WkZb`.
  - `06_sightings.jsonl` — 982,815 bytes, MD5 `e00b129937e3c2631e23ae6407b45500`, file ID `1EV-IMkvZz3-VY0iUMbFWha0mHNa9IN8C`.
  - `checksums.sha256` — 512 bytes, MD5 `1af84827fb0fbcf4790ec055d27d8946`, file ID `1KJSb7jny9m85JMO3ENwlh7BEc0G0kiPh`.
  - `manifest.json` — 535 bytes, MD5 `c2e50d6d54d71beb4b9323e419ec3acd`, file ID `1U3kGKDRFwEsVSQzNyOiC9_-LQLCC8bUd`.
- Drive-verified `r04` separated truth artifacts:
  - `edges.jsonl` — 612,599 bytes, MD5 `381ecacca212ae67674ca0dbf14b911a`, file ID `16w0opHUB4a47_z0F3cJoK6E9EOZI1AG1`.
  - `identities.jsonl` — 276,809 bytes, MD5 `430a1020dbeb104c82007b0eb3030e87`, file ID `1fHo5fU9t3gJtEBrwaG6ZO3rXQb-Qh3id`.
  - `keyplayers.json` — 267 bytes, MD5 `6ff71f9e5c886543d30d113d22f0d63a`, file ID `1UIYVRVRKEDuWx3WLQHCBxgMjbiaLyLvT`.
  - `ner_gold.jsonl` — 262,192 bytes, MD5 `5ac2da932f348341644de624a6f5a677`, file ID `1easljHi5qpiugwnJTSmGqm-8XF9ofv-7`.
  - `noise_log.jsonl` — 41,460 bytes, MD5 `ed681d054e10c7a634310675c78e4222`, file ID `1R26YGwYOmtMlpkkH51eYco4E_PKm5RmO`.
  - `relations_gold.jsonl` — 42,480 bytes, MD5 `5dc014877435e8ebc8d8b4fbbe1a0abe`, file ID `1wJY6ckjtpw5pN4Q5HcIpkiY33M0nJgXQ`.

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
- Added a high-precision FIR relation extractor that requires an explicit contact/mobile/phone linguistic cue and refuses plain co-occurrence. It produced 207 source-linked `USES_PHONE` relations for r03 in `03b_fir_relations.jsonl` (36,846 bytes, SHA-256 `c3c9ca56b2da7ea81ae9aa953125927223a2bba4b57aafa2070137a729cf66a7`).

### Entity resolution (P4 CPU-local milestone)

- Added an inference-safe `crimenet.resolve` package with Indian-name and identifier normalisation, honorific/relationship-marker handling, optional Devanagari transliteration, double-metaphone surname keys with an offline fallback, four-pass candidate blocking, and oversized-block canopy pruning.
- Implemented the plan's 14 explainable pair features, transparent logistic scoring bands (`>=0.92` auto-merge, `0.55-0.92` review, below `0.55` no merge), deterministic shared-phone/shared-vehicle merges, explicit merge evidence, automatic must-not-link constraints for distinct parties in one FIR, union-find clustering, and a hard maximum cluster size of 8.
- Added pairwise precision/recall/F1, B-cubed precision/recall/F1, cluster-count error, blocking pair completeness, and blocking fraction evaluation.
- Ran an isolated `r04` gold-mention-boundary benchmark over all 240 FIR person references. Hidden identity labels were used only by the evaluator, not the resolution package. It produced 212 clusters from 266 candidate pairs out of 28,680 full pairs.
- Measured benchmark results: blocking pair completeness `1.0000`, blocking fraction `0.009275`, pairwise precision `1.0000`, pairwise recall `0.8750`, pairwise F1 `0.9333`, B-cubed precision `1.0000`, B-cubed recall `0.9833`, B-cubed F1 `0.9916`, and cluster-count error `4`. Every planned P4 gate passes; the largest accepted cluster contains 2 records and every non-singleton cluster has source-linked evidence.
- Preserved the append-only benchmark evidence under `artifacts/entity_resolution_r04_benchmark/`: `08_er_clusters.jsonl` SHA-256 `c03ff62f58d00abfa46112cd644ecf7e7548bbb1ec66f08ac9747cc37498489b`, `08_er_pair_decisions.jsonl` SHA-256 `ad281ce12f63424865e07c061b1ac2c128c35ff2f8b160b01ed604722f6c4f46`, and `08_er_metrics.json` SHA-256 `7fc01b915953f6e2111075582a43acf31ea986b6b77f33b71516e8e811649f01`.
- This is an isolated P4 benchmark, not an end-to-end B2 claim: production `r04/08_er_clusters.jsonl` must be regenerated from B2's predicted `03_fir_entities.jsonl` after GPU training completes.
- Restored the completed 1,341-row B1 `r03/03_fir_entities.jsonl` from its Drive file ID and verified SHA-256 `10e4f9daa2dfa080deb61b66aab1691d9ca7f4ea5d0b182034733794b8d308d5` before use. The earlier 678-row rule-only local artifact was preserved as `03_fir_entities.rule_only.jsonl` rather than deleted.
- Ran inference-only P4 over the completed B1 artifact without any truth input: 230 PERSON references produced 202 clusters from 250 blocked candidate pairs, 2 review-queue pairs, and maximum cluster size 2. Local append-only outputs are `r03/08_er_clusters.jsonl` (57,576 bytes, SHA-256 `4adf08133be5b379a4988fb08688d3c42c81e290d6f76aaa8536783c62c32076`) and `r03/08_er_review_queue.jsonl` (1,000 bytes, SHA-256 `1ad1c9e4ff51856ee04f616da053afc43f719f8fb4ab1cb9c42f4f7873d2cdb2`).

### Graph construction (P5 local artifact milestone)

- Added a database-independent typed graph builder covering Person, Phone, Account, Vehicle, Camera, Organisation, Location, and FIR nodes plus CALLED, TRANSACTED_WITH, MENTIONED_IN, OBSERVED_AT, USES, OWNS, MEMBER_OF, ASSOCIATED_WITH, and CO_LOCATED relationship contracts.
- Added explicit `Unknown` handling, complete source-ref aggregation, deterministic IDs, append-only Parquet serialization, Neo4j constraints/indexes, dynamic-token allowlists, and a 5,000-row batched loader that does not require APOC.
- Added `scripts/run_graph.py` and `make graph RUN=data/runs/<run_id>`. Build-only mode needs no database; load mode requires `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`, applies constraints, wipes the target graph, and reloads the frozen artifacts.
- Materialized the full r03 graph locally from inference outputs: 3,915 nodes and 397,237 edges (212,000 CALLED, 180,000 TRANSACTED_WITH, 4,800 OBSERVED_AT, 230 MENTIONED_IN, 207 USES). Validation found zero null cells, zero duplicate node IDs, and zero unresolved endpoints.
- `r03/09_nodes.parquet` is 4,509,763 bytes with SHA-256 `fce656497b3b1c53a6beabd515724fed333925960f31e9d0ddf2575eadaa8d56`; `r03/10_edges.parquet` is 11,062,918 bytes with SHA-256 `690fe1ace9b68c5f0bab2edf41c97bd5b6f07b6f0423fb2ca412ee008f26af7d`.
- The graph database itself has not been loaded because no Neo4j instance/credentials are configured. Browser control could read the approved Drive root anonymously but could not establish a responsive signed-in Chrome upload session; Drive upload of the new 08/09/10 artifacts is therefore pending and is not claimed as complete.

### Analytics and anomaly detection (P6 CPU-local milestone)

- Added a deterministic Person-Phone-CALLED projection using only explicit `USES` edges, then computed exact degree, betweenness, weighted eigenvector, dependency-free weighted PageRank, greedy modularity communities, articulation status, and KPP-Neg fragmentation for all 202 resolved r03 Person nodes.
- Wrote `r03/11_metrics.parquet` with 202 rows, 27 communities, no nulls, and SHA-256 `bbb80e2a4b8c7e852f982bab6463e31364fac645d03773d1da752b878e4f908b`. The measured maximum projected degree is 67; this dense projection has no articulation points and therefore zero KPP-Neg fragmentation under the exact removal definition.
- Implemented and executed six explainable detectors: co-location lift, structuring, rapid pass-through, call burst, dormant reactivation, and fan-in/fan-out. Every emitted alert contains a statistic, threshold, and source refs; no detector emits a bare boolean.
- The r03 run emitted 1,000 highest-lift co-location alerts (bounded from 41,157 raw qualifying pairs for review usability) and 200 structuring alerts. The other four detectors executed but emitted zero rows at their configured thresholds; this is recorded as zero, not hidden. `r03/12_anomalies.jsonl` is 1,218,623 bytes with SHA-256 `93b0519b2c7be89a475745c333f692cc1e63f058fefe208b6de090f3bd26c943`.
- Added corroborated risk/evidence assembly over FIR, explicit phone ownership, communications, network metrics, and explainable anomaly refs. The two-independent-source rule is enforced before a person can receive a non-zero label, and every contribution retains its supporting source refs.
- The r03 risk run evaluated 202 people: 24 `Potential Suspect` and 178 `Insufficient evidence`, with top score 26/100. All top 20 have exactly two independent source types and complete evidence records containing at least two contributions and two evidence items.
- `r03/13_risk.parquet` is 13,377 bytes with SHA-256 `a2e1796912d21c4e65900b4c2f93ce5f0dc76ab1de5d1a9bd547a62576267e7d`; `r03/14_evidence.jsonl` is 41,597 bytes with SHA-256 `6d8706069a7ac93c651fcf8cb56f32671c9df29bf498620fcfb5761b4d9079f0`.
- Added the real evaluation-ledger runner and wrote `r03/15_ledger.json` (1,933 bytes, SHA-256 `07ee3a75cba1a6438a4c041a710d5ff6f77a9ea2167f5812f92f267c25f0877e`). Six of eight recorded gates pass.
- The ledger exposes rather than conceals the current ranking failure: hidden key-player recall@10 is `0.20` (2/10 slots) against target `0.70`, and the same current end-to-end ranking is below its `0.80` target. Entity resolution, blocking, top-20 corroboration, and graph endpoint integrity pass.
- P6 is not complete: account/person linkage and risk-weight calibration must improve the two failed ranking gates. The ledger is complete for the metrics currently available, but it will be regenerated as a new immutable run after calibration.

### P6 linkage and evaluation correction (2026-09-16)

- Audited the r03/r04 `keyplayers.json` generator and found that it selected the first 22 synthetic person records. That is an index-based placeholder, not a supported mapping to CAVIAR roles or to the 22 trial participants mentioned by the dataset description. The historical recall@10 value of `0.20` remains recorded for reproducibility, but it is no longer treated as a valid product-quality gate or as evidence that tuning is needed against those IDs.
- Replaced index-based key-player truth for future runs with `synthetic_structural_roles_v1`, a transparent synthetic benchmark ranked by cross-layer count, phase persistence, weighted degree, unique-neighbour count, and a seeded hash tie-break. Future truth folders also contain `keyplayers_meta.json` stating the source, selection recipe, seed, and the explicit non-guilt limitation. Frozen r03/r04 run and truth artifacts were not modified; the corrected full generator is version `0.3.0` and starts at immutable run r05.
- Added inference-safe `00_identity_registry.jsonl` generation. Each row contains only operational phone/account identifiers and a source ref; it excludes person IDs, names, addresses, communities, and covert-core labels.
- Extended graph construction to derive `Person-[:OWNS]->Account` only when an extracted `Person-[:USES]->Phone` edge exactly matches a registry phone. Each ownership edge preserves both relation and registry provenance.
- Extended P6 risk assembly to use owned-account transactions for flagged inbound value and structuring indicators. Financial contributions retain the exact transaction refs and count as a finance source only when qualifying evidence exists.
- Committed the correction as `2317f2b` and generated immutable full run `2026-09-12_r05_syn` from that exact SHA with generator `0.3.0` and seed `260903`. All seven run checksums pass. The run contains 1,400 inference-safe registry rows, 240 FIRs, 212,000 calls, 180,000 transactions, and 4,800 sightings; separated truth contains 22 structurally selected targets plus `keyplayers_meta.json`. The first selected IDs are `P-0074`, `P-0060`, `P-0047`, `P-0025`, and `P-0078`, confirming the answer key is not the first records.
- This correction makes finance usable and future evaluation defensible, but it does not claim that the ranking targets now pass. A fresh integrated run and ledger are required after B2 outputs exist.

### Backend API (P7 local milestone)

- Replaced the health-only skeleton with a run-backed artifact store and authenticated read routes for suspects, evidence, entities, timelines, time/confidence/type-filtered ego subgraphs, up to five shortest filtered paths, enriched communities, anomalies, the ER review queue, raw source-reference resolution, and the live evaluation ledger.
- Added separate analyst/supervisor bearer-token configuration and an append-only, flushed and fsynced JSONL audit record containing actor, route, method, status, timestamp, and entity ID for every request, including rejected and exceptional requests.
- Added the supervisor-only ER write path. Decisions are append-only in `logs/er_decisions.jsonl`, preserve the frozen queue, and are returned alongside both source mention records and their current canonical entity IDs.
- Added no-persistence ad-hoc FIR extraction. Until B2 produces deployable weights it explicitly identifies itself as `rule_fallback`, returns deterministic structural/legal entities plus explicit-cue relations, and never implies that the nine-type model ran.
- Added supervisor-only JSON and PDF case export with the complete evidence record, raw source resolution, unresolved-reference disclosure, standing non-guilt disclaimer, and live evaluation failures. The checked-in synthetic sample is `output/pdf/sutra_case_export_sample.pdf`.
- Connected the existing dashboard to the authenticated API without embedding or persisting credentials. The header connection flow keeps the bearer token only in page memory; after connection the dashboard loads real ranked suspects, entity names, evidence, a bounded two-hop graph, timeline events, exact raw records, the live ledger, and both sides of each ER review pair. The original synthetic mode remains as the offline fallback.
- Added a narrow localhost CORS allowlist for the supported preview ports. Canvas responses now accept explicit node/edge limits and compact large provenance arrays while retaining counts/truncation flags; complete provenance remains available through the entity, timeline, path, and raw endpoints. On the real top r03 person, the bounded live request returned 30 nodes and 90 edges, retained both root edges, and serialized to 42,819 bytes instead of the earlier multi-megabyte payload.
- Verified the store against the full local r03 artifacts: 20 ranked suspects returned, 1,200 anomaly rows, 27 communities, 8 ledger metrics, 2 ER review candidates, a resolvable top-person timeline, and successful click-through from its source ref to the FIR record.
- Authenticated real-HTTP verification returned 200 for health, evidence, paths, ad-hoc extraction, and both export formats; analyst export correctly returned 403. All five refs in the sample top-person case resolved and seven initial requests produced seven audit rows. After run/index warm-up, measured evidence response was 2.526 ms and the one-hop path response was 2.359 ms, both below the plan's 150 ms evidence target.
- The PDF sample is A4, two pages, 4,629 bytes, SHA-256 `1b5f01b754564fd560f1c1dc44fa43a51f5bbf94cd905f0738f5fd9504a95fa0`, and visually verified from 120-DPI page renders with no clipping or overlap. Programmatic re-open found two pages and all required headings/disclaimer text.
- P7 is not fully complete: accepted ER decisions need a graph-rematerialisation job rather than an in-memory mutation, `/runs/load` and job progress are not implemented, ad-hoc extraction remains the honest rule fallback until B2 weights exist, and the live-mode usability gate still needs an unaided external tester.

### Validation

- Local suite passes: `PYTHONPATH=src .venv/bin/python -m pytest -q` -> 75 passed. Ruff over `src`, `scripts`, and `tests`, plus `git diff --check`, also pass after the identity-linkage and benchmark correction.
- The latest C1 execution used a Tesla T4 and verified CUDA availability; Colab runtime connections are ephemeral and are not treated as persistent project state.

## In progress

### Nine-type FIR fine-tune (B2)

- Added the deterministic B2 data contract in `src/crimenet/nlp/token_classification.py`: the nine BIO label pairs plus `O`, strict gold/text alignment validation, crime-type-stratified 160/40/40 train/validation/test splits, overlapping-window token alignment, and overflow-logit aggregation back to exact character spans.
- Added `scripts/run_entity_finetune.py`, `scripts/run_b2_colab.py`, and `notebooks/B2_finetune_entities.ipynb`. The prepared run uses `law-ai/InLegalBERT`, max length 256, stride 128, batch 16, three epochs, learning rate 3e-5, and seed 260903; it refuses CPU execution, checksum-verifies the two `r04` Drive inputs, evaluates exact-span micro-F1, and uploads final weights and evidence artifacts to `models/nlp/inlegalbert_fir_entities_r04`.
- Validated the preparation against the full local `r04` artifacts: 240 FIRs, 2,142 aligned gold spans, and disjoint stratified splits of 160 train, 40 validation, and 40 test FIRs. Training and metrics remain pending until Colab grants a CUDA accelerator.

### Official VeRi-776 baseline

- Added a strict parser for the official `vehicle_camera_timestamp_frame` filenames and an official query/gallery evaluator that reports mAP and CMC@1 while excluding same-identity, same-camera gallery images.
- Extracted the shared frozen CLIP embedding routine so the measured VehicleX baseline and the official VeRi run use the same 512-dimensional, L2-normalised float16 contract.
- Added append-only runner `scripts/run_veri_reid.py`, end-to-end Colab orchestrator `scripts/run_veri_colab.py`, and reproducible notebook `notebooks/C1_veri776_baseline.ipynb`. They checksum-verify the private archive, evaluate the full official query/test split, and upload derived embeddings plus metrics without uploading source images.
- Source bundle `sutra-colab-source-e39b0e8.zip` (SHA-256 `ddd6fe2c468a90eaaa87bdc93014484e487e46d47c3070a09c01f37d78de93dc`) and the official-run orchestrator are prepared. On 2026-09-15 Colab connected only to a CPU runtime and explicitly reported: `Cannot connect to GPU backend` because the account had reached its current GPU usage limit. No official VeRi-776 metric is claimed until the prepared full-split runner completes on an accelerator.

## Next actions

1. Run `notebooks/C1_veri776_baseline.ipynb` when Colab again grants a T4, verify its official-split mAP/CMC@1 artifacts, and upload them to the private append-only Drive artifact folder.
2. Run the prepared `B2_finetune_entities.ipynb` on a T4, verify the nine-type exact-span validation/test metrics, and preserve the model archive and predictions in Drive.
3. Upload the checksum-verified r03 `08/09/10` artifacts to the approved Drive run folder once an authenticated Drive connection responds, then load the P5 graph into a configured Neo4j instance and execute the idempotence/performance gate twice.
4. Feed B2 predictions into the completed P4 resolver, calibrate the logistic coefficients on a train-only noise split, and write the production `r04/08_er_clusters.jsonl` without hidden-truth inputs.
5. Generate a fresh immutable integrated run with the inference-safe identity registry, rebuild 09-14, and evaluate against the documented structural benchmark. Calibrate weights only on a separate training split; never tune against evaluation IDs.
6. Add safe supervisor-triggered run loading/rematerialisation with job progress, run the dashboard usability gate with an unaided external tester, and replace the labelled rule fallback with the B2 ONNX model only after its measured GPU run succeeds.

## Operating rules and decisions

- Keep project code and local documentation in the canonical Sutra folder.
- Store large datasets, generated runs, truth data, model artifacts, and training outputs in the approved Drive tree rather than Git.
- Preserve append-only/checksum-protected behavior for Drive artifacts; do not silently overwrite differing files.
- Record measured results only after a successful run. Do not present planned or placeholder metrics as achieved results.
- Treat notebook scratch edits and Colab session files as transient; only committed repository files are canonical source.
