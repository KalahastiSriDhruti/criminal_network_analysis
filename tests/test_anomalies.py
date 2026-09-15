from datetime import UTC, datetime, timedelta

import pandas as pd

from crimenet.analytics.anomalies import (
    detect_call_bursts,
    detect_rapid_pass_through,
    detect_structuring,
)


def test_structuring_records_statistic_threshold_and_sources() -> None:
    transactions = pd.DataFrame(
        [
            {
                "ts": datetime(2026, 1, 1 + day, tzinfo=UTC),
                "txn_id": f"T-{day}",
                "src_account": "A",
                "dst_account": "B",
                "amount_inr": 900_000,
            }
            for day in range(3)
        ]
    )
    result = detect_structuring(transactions)
    assert len(result) == 1
    assert result[0].statistic["count"] == 3
    assert len(result[0].source_refs) == 3


def test_rapid_pass_through_links_inbound_and_outbound_evidence() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    transactions = pd.DataFrame(
        [
            {"ts": start, "txn_id": "IN", "src_account": "A", "dst_account": "B", "amount_inr": 1000},
            {"ts": start + timedelta(hours=2), "txn_id": "OUT", "src_account": "B", "dst_account": "C", "amount_inr": 900},
        ]
    )
    result = detect_rapid_pass_through(transactions)
    assert len(result) == 1
    assert result[0].source_refs == ["05_txn_edges.parquet#IN", "05_txn_edges.parquet#OUT"]


def test_call_burst_is_not_a_bare_boolean() -> None:
    calls = pd.DataFrame(
        [
            {
                "ts": datetime(2026, 1, 1, hour, tzinfo=UTC),
                "call_id": f"C-{hour}",
                "caller_msisdn": "9876543210",
                "callee_msisdn": f"90000000{hour:02d}",
                "tower_id": "T-1",
            }
            for hour in range(10)
        ]
    )
    result = detect_call_bursts(calls, multiplier=0.5, floor=8)
    burst = next(item for item in result if item.subjects == ["9876543210"])
    assert burst.statistic["observed"] == 10
    assert burst.threshold["minimum_calls"] == 8
    assert len(burst.source_refs) == 10
