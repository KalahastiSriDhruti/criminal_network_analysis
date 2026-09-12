from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import pandas as pd

from crimenet.schema.artifacts import CovertEdge


def _clean_label(value: object) -> str:
    text = str(value).strip()
    if not text or text.lower().startswith("unnamed:"):
        raise ValueError("covert-network node labels must be explicit")
    return text


def adjacency_to_edges(
    frame: pd.DataFrame,
    *,
    network: str,
    layer: str,
    phase: int,
    directed: bool,
) -> list[CovertEdge]:
    """Convert a labelled square adjacency matrix to the frozen edge schema."""

    if frame.shape[1] == frame.shape[0] + 1:
        row_labels = [_clean_label(value) for value in frame.iloc[:, 0]]
        matrix = frame.iloc[:, 1:].copy()
    elif frame.shape[1] == frame.shape[0]:
        row_labels = [_clean_label(value) for value in frame.index]
        matrix = frame.copy()
    else:
        raise ValueError(f"expected a square labelled matrix, got {frame.shape}")
    column_labels = [_clean_label(value) for value in matrix.columns]
    if len(row_labels) != len(column_labels):
        raise ValueError("row and column label counts differ")

    edges: list[CovertEdge] = []
    for row_index, src in enumerate(row_labels):
        for column_index, dst in enumerate(column_labels):
            if src == dst or (not directed and column_index <= row_index):
                continue
            raw_weight = matrix.iloc[row_index, column_index]
            if pd.isna(raw_weight):
                continue
            weight = float(raw_weight)
            if weight <= 0:
                continue
            edges.append(
                CovertEdge(
                    network=network,
                    layer=layer,
                    src=src,
                    dst=dst,
                    weight=weight,
                    phase=phase,
                )
            )
    return edges


def edge_list_to_edges(
    frame: pd.DataFrame, *, network: str, layer: str, phase: int
) -> list[CovertEdge]:
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    src_col = lowered.get("src") or lowered.get("source") or lowered.get("from")
    dst_col = lowered.get("dst") or lowered.get("target") or lowered.get("to")
    if src_col is None or dst_col is None:
        raise ValueError("edge list needs src/dst, source/target, or from/to columns")
    weight_col = lowered.get("weight") or lowered.get("value")
    rows: list[CovertEdge] = []
    for _, row in frame.iterrows():
        rows.append(
            CovertEdge(
                network=network,
                layer=layer,
                src=_clean_label(row[src_col]),
                dst=_clean_label(row[dst_col]),
                weight=float(row[weight_col]) if weight_col else 1.0,
                phase=phase,
            )
        )
    return rows


def bipartite_to_projected_edges(
    frame: pd.DataFrame, *, network: str, layer: str
) -> list[CovertEdge]:
    """Project a person-by-event matrix, preserving each event as a temporal phase."""

    if frame.shape[1] < 2:
        raise ValueError("two-mode matrix needs a row-label column and at least one event")
    row_labels = [_clean_label(value) for value in frame.iloc[:, 0]]
    matrix = frame.iloc[:, 1:]
    edges: list[CovertEdge] = []
    for event_index, column in enumerate(matrix.columns, start=1):
        attendees = [
            row_labels[row_index]
            for row_index, value in enumerate(matrix[column])
            if not pd.isna(value) and float(value) > 0
        ]
        for src, dst in combinations(attendees, 2):
            edges.append(
                CovertEdge(
                    network=network,
                    layer=layer,
                    src=src,
                    dst=dst,
                    weight=1.0,
                    phase=event_index,
                )
            )
    return edges


def infer_phase(path: Path) -> int:
    match = re.search(r"(?:phase|wave|slice|p)[ _-]?(\d{1,2})", path.stem, re.IGNORECASE)
    if match:
        return int(match.group(1))
    trailing = re.search(r"(\d{1,2})$", path.stem)
    return int(trailing.group(1)) if trailing else 1


def normalise_csv(
    path: Path,
    *,
    network: str,
    layer: str = "association",
    directed: bool = False,
    phase: int | None = None,
) -> list[CovertEdge]:
    frame = pd.read_csv(path)
    lowered = {str(column).strip().lower() for column in frame.columns}
    actual_phase = phase or infer_phase(path)
    if ({"src", "dst"} <= lowered) or ({"source", "target"} <= lowered) or (
        {"from", "to"} <= lowered
    ):
        return edge_list_to_edges(
            frame, network=network, layer=layer, phase=actual_phase
        )
    first_header = str(frame.columns[0]).strip().lower()
    first_column_is_label = first_header.startswith("unnamed:") or not pd.api.types.is_numeric_dtype(
        frame.iloc[:, 0]
    )
    matrix_width = frame.shape[1] - 1 if first_column_is_label else frame.shape[1]
    if matrix_width != frame.shape[0]:
        return bipartite_to_projected_edges(frame, network=network, layer=layer)
    return adjacency_to_edges(
        frame,
        network=network,
        layer=layer,
        phase=actual_phase,
        directed=directed,
    )


def write_edges(path: Path, edges: Iterable[CovertEdge]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["network", "layer", "src", "dst", "weight", "phase"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for edge in edges:
            writer.writerow(edge.model_dump())
