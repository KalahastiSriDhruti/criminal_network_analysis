from __future__ import annotations

import argparse
from pathlib import Path

from crimenet.ingest.covert import infer_phase, normalise_csv, write_edges
from crimenet.schema.artifacts import CovertEdge


def _namespace(edge: CovertEdge) -> CovertEdge:
    return edge.model_copy(
        update={"src": f"{edge.network}:{edge.src}", "dst": f"{edge.network}:{edge.dst}"}
    )


def build(input_root: Path, output: Path) -> list[CovertEdge]:
    edges: list[CovertEdge] = []

    caviar_files = sorted(
        input_root.glob("caviar/CAVIAR[0-9]*.csv"), key=infer_phase
    )
    for path in caviar_files:
        edges.extend(
            normalise_csv(
                path,
                network="caviar",
                layer="communications",
                directed=True,
            )
        )

    for path in sorted(input_root.glob("noordin/CSV/NOORDINTOP_*.csv")):
        layer = path.stem.removeprefix("NOORDINTOP_").lower().replace("&", "_and_")
        edges.extend(normalise_csv(path, network="noordin_top", layer=layer))

    hijacker_dir = input_root / "hijackers" / "CSV"
    for filename, layer in (
        ("9_11_HIJACKERS_ASSOCIATES.csv", "associates"),
        ("9_11_HIJACKERS_PRIORCONTACTS.csv", "prior_contacts"),
    ):
        edges.extend(
            normalise_csv(hijacker_dir / filename, network="hijackers_911", layer=layer)
        )

    edges.extend(
        normalise_csv(
            input_root / "london" / "CSV" / "LONDON_GANG.csv",
            network="london_gang",
            layer="association",
        )
    )
    edges.extend(
        normalise_csv(
            input_root / "montreal" / "CSV" / "MONTREALGANG.csv",
            network="montreal_street_gangs",
            layer="association",
        )
    )
    edges.extend(
        normalise_csv(
            input_root / "ndrangheta" / "CSV" / "NDRANGHETAMAFIA_2M.csv",
            network="ndrangheta_mafia_2",
            layer="coattendance",
        )
    )
    edges.extend(
        normalise_csv(
            input_root / "cocaine" / "CSV" / "COCAINE_DEALING.csv",
            network="cocaine_dealing",
            layer="association",
        )
    )

    namespaced = [_namespace(edge) for edge in edges]
    namespaced.sort(key=lambda edge: (edge.network, edge.phase, edge.layer, edge.src, edge.dst))
    write_edges(output, namespaced)
    return namespaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the seven-network P1 covert topology")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/covert/edges.csv"))
    args = parser.parse_args()
    edges = build(args.input_root, args.output)
    print(f"wrote {len(edges)} normalised covert edges to {args.output}")


if __name__ == "__main__":
    main()
