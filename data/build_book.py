"""Rebuild the order book for one day and check it against Tardis's own snapshots and quotes.

    uv run python data/build_book.py --date 2026-11-01

Writes data/derived/<symbol>_<date>_book.parquet (top 3 levels per side after every
event time) and reports/book_check_<date>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from lob_research.ladder import DEPTH_CHECK, rebuild

ROOT = Path(__file__).resolve().parents[1]
CHECK_EVERY = 100  # compare top 25 levels at every 100th Tardis snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()
    parquet = ROOT / "data" / "parquet"
    snap_path = parquet / "book_snapshot_25" / args.symbol / f"{args.date}.parquet"

    # Tardis may write several snapshots with one timestamp; the last one is the state after all of them.
    # The full table is ~1.7 GB in memory, so pick the rows using the timestamp column alone.
    ts = pl.read_parquet(snap_path, columns=["timestamp"]).with_row_index()
    rows = ts.filter(pl.col("timestamp").is_last_distinct())["index"].gather_every(CHECK_EVERY)
    sample = pl.scan_parquet(snap_path).with_row_index().filter(pl.col("index").is_in(rows.implode())).drop("index").collect()
    t0 = time.time()
    out = ROOT / "data" / "derived" / f"{args.symbol}_{args.date}_book.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = rebuild(parquet / "incremental_book_L2" / args.symbol / f"{args.date}.parquet", out,
                    check_timestamps=sample["timestamp"].to_numpy())
    seconds = time.time() - t0

    # 1. top 25 levels vs Tardis snapshots
    ours = stats.pop("check")
    joined = sample.join(ours, on="timestamp", suffix="_ours")
    cols = [f"{s}_{f}_{i}" for i in range(DEPTH_CHECK) for s in ("bid", "ask") for f in ("price", "amount")]
    a = joined.select(cols).to_numpy()
    b = joined.select([c + "_ours" for c in cols]).to_numpy()
    same = np.isclose(a, b, rtol=0, atol=1e-9) | (np.isnan(a) & (np.isnan(b) | (b == 0)))
    row_match = same.all(axis=1)
    level1 = [c for c in cols if c.endswith("_0")]
    l1 = same[:, [cols.index(c) for c in level1]].all(axis=1)

    # 2. best bid/ask vs Tardis quotes (exact timestamps present in both)
    book = pl.read_parquet(out, columns=["timestamp", "bid_price_0", "bid_size_0", "ask_price_0", "ask_size_0"])
    quotes = pl.read_parquet(parquet / "quotes" / args.symbol / f"{args.date}.parquet").unique("timestamp", keep="last")
    q = quotes.join(book, on="timestamp")
    quote_match = (
        (q["bid_price"] == q["bid_price_0"]) & (q["ask_price"] == q["ask_price_0"])
        & ((q["bid_amount"] - q["bid_size_0"]).abs() < 1e-9) & ((q["ask_amount"] - q["ask_size_0"]).abs() < 1e-9)
    )
    report = {
        **stats,
        "seconds": round(seconds, 1),
        "snapshot_checks": len(joined),
        "snapshot_top25_exact_match_pct": float(100 * row_match.mean()),
        "snapshot_level1_exact_match_pct": float(100 * l1.mean()),
        "quotes_compared": q.height,
        "quotes_exact_match_pct": float(100 * quote_match.mean()),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"book_check_{args.date}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not row_match.all():
        bad = joined.filter(~pl.Series(row_match)).head(3)
        print("first mismatching snapshot times:", bad["timestamp"].to_list())


if __name__ == "__main__":
    main()
