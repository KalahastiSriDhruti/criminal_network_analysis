# Project Sutra

Sutra is an explainable, investigator-led system for joining FIR, call, transaction,
vehicle and camera records into an auditable multi-relational network.

The build follows `sutra-build-plan.html`. The repository is currently at **P0 complete / P1
started**: its artifact contract, standing-order tests, CI, seeded world generator and
investigator-interface prototype are runnable.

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
| P1 Ground-truth world | In progress | deterministic identities, edges, FIRs, CDRs, transactions, sightings, truth files |
| P2–P6 Models and analytics | Not started | interfaces are frozen in the schema |
| P7 Dashboard | Prototype | static interactive dashboard in `dist/index.html` |
| P8 Freeze and rehearsal | Not started | follows integration of the full pipeline |

The prototype contains synthetic demonstration records only. It does not assert anything about
real people.

