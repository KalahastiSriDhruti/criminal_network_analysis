from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

from crimenet.resolve.normalise import normalise_identifier, normalise_phone
from crimenet.schema.artifacts import AnomalyRecord


def _anomaly_id(detector: str, *parts: object) -> str:
    value = "\x1f".join(map(str, (detector, *parts)))
    return f"anomaly-{hashlib.sha256(value.encode()).hexdigest()[:16]}"


def detect_structuring(
    transactions: pd.DataFrame,
    *,
    reporting_threshold: float = 1_000_000,
    window_days: int = 7,
    minimum_count: int = 3,
) -> list[AnomalyRecord]:
    frame = transactions.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    eligible = frame.loc[
        (frame["amount_inr"] >= reporting_threshold * 0.85)
        & (frame["amount_inr"] < reporting_threshold)
    ]
    output: list[AnomalyRecord] = []
    for (src, dst), group in eligible.groupby(["src_account", "dst_account"], sort=True):
        group = group.sort_values("ts")
        stamps = list(group["ts"])
        for start in range(len(group)):
            stop = start
            while stop < len(group) and (stamps[stop] - stamps[start]).days <= window_days:
                stop += 1
            window = group.iloc[start:stop]
            if len(window) < minimum_count:
                continue
            refs = [f"05_txn_edges.parquet#{value}" for value in window["txn_id"]]
            output.append(
                AnomalyRecord(
                    anomaly_id=_anomaly_id("structuring", src, dst, stamps[start]),
                    detector="structuring",
                    subjects=[normalise_identifier(src), normalise_identifier(dst)],
                    window=f"{window_days}d",
                    statistic={
                        "count": len(window),
                        "total_inr": float(window["amount_inr"].sum()),
                    },
                    threshold={
                        "minimum_count": minimum_count,
                        "lower_inr": reporting_threshold * 0.85,
                        "upper_inr": reporting_threshold,
                    },
                    source_refs=refs,
                )
            )
            break
    return output


def detect_rapid_pass_through(
    transactions: pd.DataFrame,
    *,
    window_hours: int = 24,
    retained_fraction: float = 0.8,
) -> list[AnomalyRecord]:
    frame = transactions.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    inbound: dict[str, list[object]] = defaultdict(list)
    outbound: dict[str, list[object]] = defaultdict(list)
    for row in frame.sort_values("ts").itertuples(index=False):
        inbound[row.dst_account].append(row)
        outbound[row.src_account].append(row)
    output: list[AnomalyRecord] = []
    horizon = pd.Timedelta(hours=window_hours)
    for account in sorted(set(inbound) & set(outbound)):
        for incoming in inbound[account]:
            match = next(
                (
                    outgoing
                    for outgoing in outbound[account]
                    if incoming.ts <= outgoing.ts <= incoming.ts + horizon
                    and outgoing.amount_inr >= incoming.amount_inr * retained_fraction
                ),
                None,
            )
            if match is None:
                continue
            output.append(
                AnomalyRecord(
                    anomaly_id=_anomaly_id(
                        "rapid_pass_through", account, incoming.txn_id, match.txn_id
                    ),
                    detector="rapid_pass_through",
                    subjects=[normalise_identifier(account)],
                    window=f"{window_hours}h",
                    statistic={
                        "inbound_inr": float(incoming.amount_inr),
                        "outbound_inr": float(match.amount_inr),
                        "retained_fraction": float(match.amount_inr / incoming.amount_inr),
                    },
                    threshold={"minimum_fraction": retained_fraction},
                    source_refs=[
                        f"05_txn_edges.parquet#{incoming.txn_id}",
                        f"05_txn_edges.parquet#{match.txn_id}",
                    ],
                )
            )
            break
    return output


def detect_fan_in_out(
    transactions: pd.DataFrame,
    *,
    minimum_counterparties: int = 10,
) -> list[AnomalyRecord]:
    frame = transactions.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    frame["day"] = frame["ts"].dt.strftime("%Y-%m-%d")
    events: list[dict[str, str]] = []
    for row in frame.itertuples(index=False):
        events.extend(
            [
                {"account": row.src_account, "counterparty": row.dst_account, "day": row.day, "txn_id": row.txn_id},
                {"account": row.dst_account, "counterparty": row.src_account, "day": row.day, "txn_id": row.txn_id},
            ]
        )
    output: list[AnomalyRecord] = []
    for (account, day), group in pd.DataFrame(events).groupby(["account", "day"], sort=True):
        count = group["counterparty"].nunique()
        if count < minimum_counterparties:
            continue
        output.append(
            AnomalyRecord(
                anomaly_id=_anomaly_id("fan_in_out", account, day),
                detector="fan_in_out",
                subjects=[normalise_identifier(account)],
                window="1d",
                statistic={"unique_counterparties": int(count), "transaction_count": len(group)},
                threshold={"minimum_counterparties": minimum_counterparties},
                source_refs=[f"05_txn_edges.parquet#{value}" for value in group["txn_id"]],
            )
        )
    return output


def _phone_events(calls: pd.DataFrame) -> pd.DataFrame:
    frame = calls.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    rows: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        for phone in (row.caller_msisdn, row.callee_msisdn):
            rows.append(
                {
                    "phone": normalise_phone(phone),
                    "ts": row.ts,
                    "tower_id": row.tower_id,
                    "call_id": row.call_id,
                }
            )
    return pd.DataFrame(rows)


def detect_call_bursts(calls: pd.DataFrame, *, multiplier: float = 3.0, floor: int = 8) -> list[AnomalyRecord]:
    events = _phone_events(calls)
    events["day"] = events["ts"].dt.strftime("%Y-%m-%d")
    counts = events.groupby(["phone", "day"], sort=True).size().rename("count").reset_index()
    baseline = counts.groupby("phone")["count"].median()
    output: list[AnomalyRecord] = []
    for row in counts.itertuples(index=False):
        threshold = max(floor, float(baseline[row.phone]) * multiplier)
        if row.count < threshold:
            continue
        refs = events.loc[
            (events["phone"] == row.phone) & (events["day"] == row.day), "call_id"
        ]
        output.append(
            AnomalyRecord(
                anomaly_id=_anomaly_id("call_burst", row.phone, row.day),
                detector="call_burst",
                subjects=[row.phone],
                window="1d",
                statistic={"observed": int(row.count), "baseline": float(baseline[row.phone])},
                threshold={"multiplier": multiplier, "minimum_calls": floor},
                source_refs=[f"04_cdr_calls.parquet#{value}" for value in refs],
            )
        )
    return output


def detect_dormant_reactivation(calls: pd.DataFrame, *, minimum_gap_days: int = 30) -> list[AnomalyRecord]:
    events = _phone_events(calls).sort_values(["phone", "ts"])
    output: list[AnomalyRecord] = []
    for phone, group in events.groupby("phone", sort=True):
        stamps = list(group["ts"])
        for index in range(1, len(stamps)):
            gap = (stamps[index] - stamps[index - 1]).total_seconds() / 86400
            if gap < minimum_gap_days:
                continue
            rows = group.iloc[index - 1 : index + 1]
            output.append(
                AnomalyRecord(
                    anomaly_id=_anomaly_id("dormant_reactivation", phone, stamps[index]),
                    detector="dormant_reactivation",
                    subjects=[phone],
                    window=f"{gap:.1f}d gap",
                    statistic={"gap_days": gap},
                    threshold={"minimum_gap_days": minimum_gap_days},
                    source_refs=[f"04_cdr_calls.parquet#{value}" for value in rows["call_id"]],
                )
            )
            break
    return output


def detect_colocation_lift(
    calls: pd.DataFrame,
    *,
    window_minutes: int = 15,
    minimum_observed: int = 3,
    minimum_lift: float = 5.0,
    busy_bucket_cap: int = 50,
    max_results: int = 1000,
) -> list[AnomalyRecord]:
    events = _phone_events(calls)
    events["window"] = events["ts"].dt.floor(f"{window_minutes}min")
    pair_counts: Counter[tuple[str, str]] = Counter()
    phone_windows: Counter[str] = Counter()
    pair_refs: dict[tuple[str, str], list[str]] = defaultdict(list)
    bucket_count = 0
    for _, group in events.groupby(["tower_id", "window"], sort=False):
        phones = sorted(set(group["phone"]))
        if len(phones) > busy_bucket_cap:
            continue
        bucket_count += 1
        phone_windows.update(phones)
        refs = list(dict.fromkeys(group["call_id"]))
        for pair in combinations(phones, 2):
            pair_counts[pair] += 1
            if len(pair_refs[pair]) < 20:
                pair_refs[pair].extend(refs[: 20 - len(pair_refs[pair])])
    output: list[AnomalyRecord] = []
    for pair, observed in pair_counts.items():
        if observed < minimum_observed or bucket_count == 0:
            continue
        expected = phone_windows[pair[0]] * phone_windows[pair[1]] / bucket_count
        lift = observed / expected if expected else 0.0
        if lift < minimum_lift:
            continue
        output.append(
            AnomalyRecord(
                anomaly_id=_anomaly_id("colocation_lift", *pair),
                detector="colocation_lift",
                subjects=list(pair),
                window=f"{window_minutes}m",
                statistic={"observed": observed, "expected": expected, "lift": lift},
                threshold={"minimum_observed": minimum_observed, "minimum_lift": minimum_lift},
                source_refs=[f"04_cdr_calls.parquet#{value}" for value in pair_refs[pair]],
            )
        )
    if max_results < 1:
        raise ValueError("max_results must be positive")
    return sorted(
        output,
        key=lambda item: (
            -float(item.statistic["lift"]),
            -int(item.statistic["observed"]),
            item.anomaly_id,
        ),
    )[:max_results]
