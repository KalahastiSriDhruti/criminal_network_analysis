# Project Sutra

Sutra is an explainable, investigator-led system for joining FIR, call, transaction,
vehicle and camera records into an auditable multi-relational network.

The build follows `sutra-build-plan.html`. P0/P1 and the CPU-local portions of P2/P4 are
complete. The repository also contains the P5 graph artifact builder and batched Neo4j loader;
the B2 and official VeRi jobs are prepared and wait only for Colab GPU quota.

## Start locally

```bash
make setup
make verify
make world-smoke
make ui
```

- Investigator prototype: `http://127.0.0.1:5173`
- Generated smoke runs: `data/runs/`
- Hidden synthetic answer keys: `truth/` (gitignored)

## Shared storage and Colab

Large datasets, trained weights and run artifacts belong in the project Google Drive, not Git.
The approved folder and layout are declared in `manifests/storage.yaml`. Open
`notebooks/A0_drive_bootstrap.ipynb` in Colab to create the layout and idempotently copy the
directly available 599.7 MiB VehicleX-to-VeRi synthetic fallback into `datasets/raw`.

VeRi-776 access was granted on 13 September 2026. Its checksum-verified private Drive copy is
registered in `manifests/storage.yaml`; it remains non-commercial research data and must not be
exposed or redistributed. `notebooks/C1_veri776_baseline.ipynb` evaluates the official split.

## Safety invariants

- Outputs use **Potential Suspect**, never a determination of guilt.
- A score requires at least two independent evidence sources.
- Missing data is the explicit sentinel `Unknown`.
- Every derived fact carries a resolvable `source_ref`.
- Synthetic generation is import-banned from inference and API packages.
- Protected attributes are not available to the risk model.
- Risk scores cannot trigger an autonomous action.
- Synthetic key-player labels are structurally derived with a documented recipe, never from record order.

## Current status

| Phase | Status | Included now |
|---|---|---|
| P0 Foundations | Complete | package, schema, tests, CI, Makefile, dataset register, stub run |
| P1 Ground-truth world | Complete | immutable r03/r04 full worlds, nine-type gold, noise logs, separated truth, Drive checksums |
| P2 Legal NLP | In progress | B1 complete; nine-type B2 fine-tune prepared and waiting for Colab GPU quota |
| P3 Vehicle vision | In progress | VehicleX CLIP baseline complete; official VeRi-776 baseline runner and Colab notebook ready |
| P4 Entity resolution | Complete locally | 14 features, blocking, decision bands, constraints, provenance, all isolated benchmark gates passed |
| P5 Graph | In progress | typed 09/10 builder, 5,000-row Neo4j loader, constraints; full r03 artifacts materialized locally |
| P6 Analytics and risk | In progress | centralities, detectors, corroborated risk/evidence, person-account finance linkage; fresh defensible ranking ledger pending |
| P7 Backend/dashboard | In progress | authenticated, audited API plus live/offline investigator dashboard; run loading and graph rematerialisation remain |
| P7 Dashboard | Live + fallback | real r03 API mode with in-memory token, raw click-through, review and ledger; synthetic fallback works offline |
| P8 Freeze and rehearsal | Not started | follows integration of the full pipeline |

The prototype contains synthetic demonstration records only. It does not assert anything about
real people.

The CPU-only P2 baseline can be run without Colab or model weights. Choose a fresh output
directory because stage artifacts are append-only:

```bash
.venv/bin/python scripts/run_rule_ner.py \
  data/runs/<run_id>/01_fir_docs.jsonl \
  /path/to/fresh-stage-output
```

On the current 240-FIR full synthetic run this validates and writes 678 deterministic mentions:
216 phones, 192 vehicles and 270 legal provisions. Combined runs will write model candidates
alongside rule candidates in `02_ner_spans.jsonl`; `nlp/merge.py` resolves overlaps into the frozen
`03_fir_entities.jsonl` contract while retaining every losing candidate for audit and the
Confidence Lens.

Build graph artifacts from any run containing frozen 01/03/04/05/06/08 inputs:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_graph.py \
  --run-dir data/runs/<run_id> --build-only
```

Omit `--build-only` and provide `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`
to apply constraints, wipe, and batch-load the graph.

## Run the local API

The API binds to localhost only and requires a token on every route. Point it at an explicit frozen
run; it never silently substitutes fixture data.

```bash
export SUTRA_RUN=data/runs/2026-09-12_r03_syn
export API_TOKEN='replace-with-a-long-random-analyst-token'
export ADMIN_API_TOKEN='replace-with-a-different-supervisor-token'
make api
```

Send `Authorization: Bearer <token>` with each request. Interactive docs are disabled so there is no
unauthenticated metadata route. Analysts can read evidence, filtered subgraphs and paths, raw
records, metrics, and rule-only ad-hoc extraction. The supervisor token is required for
entity-resolution decisions and JSON/PDF case export. Audit events append to
`logs/api_audit.jsonl`; review decisions append separately to `logs/er_decisions.jsonl` and never
rewrite the frozen `08_er_review_queue.jsonl` artifact.

In a second terminal run `make ui`, open `http://127.0.0.1:5173`, and click **Demo data** in
the header. Enter the API URL and token to switch to the real frozen run. The token remains only in
page memory and is cleared on refresh. If the API is unavailable, the original synthetic demo stays
usable for offline rehearsal.
