"""Tardis URL and CSV -> Parquet conversion, on tiny files written in the test."""

from __future__ import annotations

import gzip
from datetime import date, datetime

import polars as pl

from lob_research.tardis import COLUMNS, csv_to_parquet, dataset_url


def test_url():
    assert dataset_url("incremental_book_L2", "BTCUSDT", date(2026, 11, 1)) == (
        "https://datasets.tardis.dev/v1/binance-futures/incremental_book_L2/2026/11/01/BTCUSDT.csv.gz"
    )


def write_gz(path, text):
    with gzip.open(path, "wt") as f:
        f.write(text)


def test_incremental_book_conversion_keeps_order_and_types(tmp_path):
    csv = tmp_path / "book.csv.gz"
    write_gz(
        csv,
        "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n"
        "binance-futures,BTCUSDT,1793491200000000,1793491200001000,true,ask,70000.1,1.5\n"
        "binance-futures,BTCUSDT,1793491200000000,1793491200001000,true,bid,70000.0,2.0\n"
        "binance-futures,BTCUSDT,1793491200250000,1793491200251000,false,ask,70000.1,0\n",
    )
    rows = csv_to_parquet(csv, "incremental_book_L2", tmp_path / "out.parquet")
    df = pl.read_parquet(tmp_path / "out.parquet")
    assert rows == 3
    assert df.columns == ["ts", "timestamp", "local_timestamp", "is_snapshot", "side", "price", "amount"]
    assert df["is_snapshot"].to_list() == [True, True, False]
    assert df["amount"].to_list() == [1.5, 2.0, 0.0]
    assert df["ts"][2] == datetime(2026, 11, 1, 0, 0, 0, 250_000)


def test_snapshot_25_columns_interleave_ask_and_bid_per_level(tmp_path):
    names = list(COLUMNS["book_snapshot_25"])
    assert names[4:8] == ["ask_price_0", "ask_amount_0", "bid_price_0", "bid_amount_0"]
    assert len(names) == 4 + 25 * 4
    header = "exchange,symbol,timestamp,local_timestamp," + ",".join(
        f"{s}s[{i}].{f}" for i in range(25) for s in ("ask", "bid") for f in ("price", "amount")
    )
    values = ",".join(str(100 + i) for i in range(100))
    csv = tmp_path / "snap.csv.gz"
    write_gz(csv, f"{header}\nbinance-futures,BTCUSDT,1793491200000000,1793491200000000,{values}\n")
    csv_to_parquet(csv, "book_snapshot_25", tmp_path / "snap.parquet")
    row = pl.read_parquet(tmp_path / "snap.parquet").row(0, named=True)
    assert (row["ask_price_0"], row["ask_amount_0"], row["bid_price_0"], row["bid_amount_0"]) == (100, 101, 102, 103)
