from __future__ import annotations

import argparse
from pathlib import Path

from crimenet.ingest.covert import normalise_csv, write_edges


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalise UCINET-exported covert-network CSVs")
    parser.add_argument("input", type=Path, help="CSV file or directory containing CSV files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--network", required=True)
    parser.add_argument("--layer", default="association")
    parser.add_argument("--directed", action="store_true")
    args = parser.parse_args()

    inputs = sorted(args.input.rglob("*.csv")) if args.input.is_dir() else [args.input]
    if not inputs:
        raise SystemExit(f"no CSV files found under {args.input}")
    edges = []
    for path in inputs:
        edges.extend(
            normalise_csv(
                path,
                network=args.network,
                layer=args.layer,
                directed=args.directed,
            )
        )
    write_edges(args.output, edges)
    print(f"wrote {len(edges)} edges across {len(inputs)} input file(s) to {args.output}")


if __name__ == "__main__":
    main()
