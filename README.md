# Project Sutra

Sutra is an explainable, investigator-led system for joining FIR, call, transaction,
vehicle and camera records into an auditable multi-relational network.

The build follows `sutra-build-plan.html`. The repository is currently at **P0 complete / P1
in progress**: its artifact contract, standing-order tests, CI, seeded world generator,
covert-network normaliser and investigator-interface prototype are runnable.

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

## Current status

| Phase | Status | Included now |
|---|---|---|
| P0 Foundations | Complete | package, schema, tests, CI, Makefile, dataset register, stub run |
| P1 Ground-truth world | In progress | 7 normalized covert networks / 4,630 edges, deterministic identities, exact noise plan, 5 FIR variants per crime, CDRs, transactions, sightings, truth files |
| P2 Legal NLP | In progress | deterministic structural extractor, precedence-aware merge, candidate audit trail, append-only stage runner |
| P3 Vehicle vision | In progress | VehicleX CLIP baseline complete; official VeRi-776 baseline runner and Colab notebook ready |
| P4–P6 Resolution, graph, risk | Not started | interfaces are frozen in the schema |
| P7 Dashboard | Prototype | static interactive dashboard in `dist/index.html` |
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
