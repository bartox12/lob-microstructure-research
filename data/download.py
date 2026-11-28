"""Download one day of Binance USD-M futures data from Tardis.dev and convert it to Parquet.

    uv run python data/download.py --date 2026-11-01

Only the first day of each month is free without an API key. Files can be
several GB; the gzipped CSVs are kept in data/raw/ (so a conversion can be
re-run) and the Parquet files go to data/parquet/<data_type>/<symbol>/<date>.parquet.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

from lob_research.tardis import COLUMNS, csv_to_parquet, dataset_url, download

DATA_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--datasets", nargs="+", default=list(COLUMNS), choices=list(COLUMNS))
    args = parser.parse_args()
    if args.date.day != 1:
        print("warning: only the first day of a month is free without an API key")

    for data_type in args.datasets:
        t0 = time.time()
        raw = DATA_DIR / "raw" / data_type / args.symbol / f"{args.date}.csv.gz"
        download(dataset_url(data_type, args.symbol, args.date), raw)
        out = DATA_DIR / "parquet" / data_type / args.symbol / f"{args.date}.parquet"
        rows = csv_to_parquet(raw, data_type, out)
        print(
            f"{data_type}: {raw.stat().st_size / 1e6:,.0f} MB gz -> {rows:,} rows, "
            f"{out.stat().st_size / 1e6:,.0f} MB parquet ({time.time() - t0:.0f} s)"
        )


if __name__ == "__main__":
    main()
