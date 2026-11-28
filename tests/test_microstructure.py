"""Sign conventions and timing for Q1-Q3 samples."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from lob_research.microstructure import add_top_of_book_fields, passive_fills, states_at

T0 = datetime(2026, 11, 1)


def book_rows(rows):
    """rows: (ms, bid, bid size, ask, ask size)."""
    return add_top_of_book_fields(pl.DataFrame({
        "ts": [T0 + timedelta(milliseconds=r[0]) for r in rows],
        "bid_price_0": [r[1] for r in rows], "bid_size_0": [r[2] for r in rows],
        "ask_price_0": [r[3] for r in rows], "ask_size_0": [r[4] for r in rows],
    }).with_columns(pl.col("ts").dt.cast_time_unit("us")))


BOOK = book_rows([
    (0, 100.0, 9.0, 100.1, 1.0),     # strong bid queue
    (10, 100.0, 9.0, 100.1, 0.5),    # ask queue shrinks, mid unchanged
    (20, 100.1, 2.0, 100.2, 3.0),    # ask depleted, book moves up one tick
    (30, 100.0, 1.0, 100.1, 4.0),    # moves down
])


def test_imbalance_and_microprice():
    first = BOOK.row(0, named=True)
    assert np.isclose(first["imbalance"], 0.9)
    # microprice sits near the ask when the bid queue is large
    assert np.isclose(first["microprice"], (100.1 * 9 + 100.0 * 1) / 10)


def test_next_move_looks_past_unchanged_rows():
    assert BOOK["next_move"].to_list()[:3] == [1, 1, -1]
    assert BOOK["next_move_ts"][0] == T0 + timedelta(milliseconds=20)


def test_state_as_of_time_uses_only_the_past():
    s = states_at(BOOK, pl.Series([T0 + timedelta(milliseconds=15)]).dt.cast_time_unit("us"))
    assert s["ask_size_0"][0] == 0.5  # the 10 ms row, not the 20 ms one


def test_passive_fill_markout_signs():
    trades = pl.DataFrame({
        "ts": [T0 + timedelta(milliseconds=20)],  # same timestamp as the book move it caused
        "price": [100.1], "amount": [0.5], "side": ["buy"],  # aggressor buys -> maker sold at the ask
    }).with_columns(pl.col("ts").dt.cast_time_unit("us"))
    f = passive_fills(trades, BOOK, [0.005]).row(0, named=True)
    assert f["maker_side"] == -1
    assert np.isclose(f["mid"], 100.05)  # book strictly before the trade
    assert np.isclose(f["fill_vs_mid_bp"], (100.1 - 100.05) / 100.1 * 1e4)
    assert f["at_touch"]  # filled at the best ask of the last published book
    # 5 ms later the mid is 100.15: the maker sold at 100.1 and lost 0.05
    assert np.isclose(f["markout_0.005s_bp"], -(100.15 - 100.1) / 100.1 * 1e4)
