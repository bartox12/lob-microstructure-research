"""Price-ladder book: hand-made cases plus a comparison with a simple reference book on random updates."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from lob_research.ladder import rebuild

T0 = 1_793_491_200_000_000  # 2026-11-01 00:00 UTC in microseconds


def write_updates(path, rows):
    """rows: (timestamp offset in us, is_snapshot, side, price, amount)."""
    pl.DataFrame(
        {
            "timestamp": [T0 + r[0] for r in rows],
            "is_snapshot": [r[1] for r in rows],
            "side": [r[2] for r in rows],
            "price": [r[3] for r in rows],
            "amount": [r[4] for r in rows],
        }
    ).write_parquet(path)


def test_snapshot_then_updates(tmp_path):
    write_updates(tmp_path / "u.parquet", [
        (0, False, "bid", 99.0, 5.0),   # before the first snapshot: must be ignored
        (1, True, "bid", 100.0, 1.0),
        (1, True, "bid", 99.9, 2.0),
        (1, True, "ask", 100.1, 3.0),
        (1, True, "ask", 100.3, 4.0),
        (2, False, "bid", 100.0, 0.0),  # best bid emptied -> best becomes 99.9
        (2, False, "ask", 100.2, 7.0),  # new level behind the best ask
        (3, False, "ask", 100.1, 0.0),  # best ask emptied -> 100.2
    ])
    stats = rebuild(tmp_path / "u.parquet", tmp_path / "book.parquet")
    book = pl.read_parquet(tmp_path / "book.parquet")
    assert stats["updates_skipped_before_first_snapshot"] == 1
    assert book["timestamp"].to_list() == [T0 + 1, T0 + 2, T0 + 3]
    first, second, third = book.rows(named=True)
    assert (first["bid_price_0"], first["bid_size_0"], first["ask_price_0"], first["ask_size_0"]) == (100.0, 1.0, 100.1, 3.0)
    assert second["bid_price_0"] == 99.9 and np.isnan(second["bid_price_1"])  # only one bid level left
    assert second["ask_price_1"] == 100.2
    assert (third["ask_price_0"], third["ask_size_0"], third["ask_price_1"]) == (100.2, 7.0, 100.3)


def reference_top(book: dict[float, float], side: str, k: int):
    """Obviously-correct top-k levels: sort all non-empty prices."""
    prices = sorted((p for p, a in book.items() if a > 0), reverse=(side == "bid"))[:k]
    return prices, [book[p] for p in prices]


def test_matches_reference_book_on_random_updates(tmp_path):
    rng = np.random.default_rng(0)
    rows = [(0, True, "bid", round(100.0 - 0.1 * i, 1), 1.0 + i) for i in range(10)]
    rows += [(0, True, "ask", round(100.1 + 0.1 * i, 1), 1.0 + i) for i in range(10)]
    bids = {r[3]: r[4] for r in rows if r[2] == "bid"}
    asks = {r[3]: r[4] for r in rows if r[2] == "ask"}
    expected = []
    for t in range(1, 20_001):
        side = "bid" if rng.random() < 0.5 else "ask"
        book = bids if side == "bid" else asks
        best_bid = max((p for p, a in bids.items() if a > 0), default=100.0)
        best_ask = min((p for p, a in asks.items() if a > 0), default=100.1)
        # prices near the touch, never crossing the other side
        if side == "bid":
            price = round(best_ask - 0.1 * rng.integers(1, 15), 1)
        else:
            price = round(best_bid + 0.1 * rng.integers(1, 15), 1)
        amount = 0.0 if rng.random() < 0.4 else float(rng.integers(1, 50)) / 10
        book[price] = amount
        rows.append((t, False, side, price, amount))
        expected.append((reference_top(bids, "bid", 3), reference_top(asks, "ask", 3)))
    write_updates(tmp_path / "u.parquet", rows)
    rebuild(tmp_path / "u.parquet", tmp_path / "book.parquet", chunk_rows=3_333)  # many chunks on purpose
    book = pl.read_parquet(tmp_path / "book.parquet").slice(1)  # row 0 is the snapshot itself
    assert book.height == len(expected)
    for row, ((bp, bs), (ap, as_)) in zip(book.iter_rows(named=True), expected):
        got_bp = [row[f"bid_price_{i}"] for i in range(len(bp))]
        got_ap = [row[f"ask_price_{i}"] for i in range(len(ap))]
        assert got_bp == pytest.approx(bp) and got_ap == pytest.approx(ap)
        assert [row[f"bid_size_{i}"] for i in range(len(bs))] == bs
        assert [row[f"ask_size_{i}"] for i in range(len(as_))] == as_
