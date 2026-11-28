"""Download Tardis.dev CSV datasets and convert them to Parquet.

Tardis records exchange WebSocket feeds and publishes normalised daily CSV
files. Files for the first day of each month are free without an API key.

URL: https://datasets.tardis.dev/v1/{exchange}/{data_type}/{YYYY}/{MM}/{DD}/{symbol}.csv.gz

Data types used here (columns from the Tardis documentation):
    incremental_book_L2  one row per changed price level. `amount` is the NEW total
                         size at that price (not a change); 0 means the level is gone.
                         Rows with is_snapshot = true rebuild the book from scratch.
    trades               one row per trade; `side` is the aggressor (taker) side.
    quotes               best bid and ask, one row whenever the top of the book changes.
    book_snapshot_25     top 25 levels per side, one row per book change. Used to check
                         our own book reconstruction.

Timestamps are microseconds since epoch (UTC). Row order in the files is the
order of events, so the conversion keeps it.
"""

from __future__ import annotations

import urllib.request
from datetime import date
from pathlib import Path

import duckdb

BASE_URL = "https://datasets.tardis.dev/v1"
EXCHANGE = "binance-futures"

COMMON = {"exchange": "VARCHAR", "symbol": "VARCHAR", "timestamp": "BIGINT", "local_timestamp": "BIGINT"}
COLUMNS: dict[str, dict[str, str]] = {
    "incremental_book_L2": {**COMMON, "is_snapshot": "BOOLEAN", "side": "VARCHAR", "price": "DOUBLE", "amount": "DOUBLE"},
    "trades": {**COMMON, "id": "VARCHAR", "side": "VARCHAR", "price": "DOUBLE", "amount": "DOUBLE"},
    "quotes": {**COMMON, "ask_amount": "DOUBLE", "ask_price": "DOUBLE", "bid_price": "DOUBLE", "bid_amount": "DOUBLE"},
}


def snapshot_25_columns() -> dict[str, str]:
    """Column order in the file: asks[i].price, asks[i].amount, bids[i].price, bids[i].amount per level."""
    cols = dict(COMMON)
    for level in range(25):
        for side in ("ask", "bid"):
            cols[f"{side}_price_{level}"] = "DOUBLE"
            cols[f"{side}_amount_{level}"] = "DOUBLE"
    return cols


COLUMNS["book_snapshot_25"] = snapshot_25_columns()


def dataset_url(data_type: str, symbol: str, day: date, exchange: str = EXCHANGE) -> str:
    return f"{BASE_URL}/{exchange}/{data_type}/{day:%Y/%m/%d}/{symbol}.csv.gz"


def download(url: str, path: Path, chunk_mb: int = 4) -> Path:
    """Stream a file to disk (it can be gigabytes). Skips files already downloaded."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "lob-microstructure-research"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        expected = response.headers.get("Content-Length")
        while chunk := response.read(chunk_mb * 2**20):
            out.write(chunk)
    if expected is not None and partial.stat().st_size != int(expected):
        raise OSError(f"incomplete download of {url}: {partial.stat().st_size} of {expected} bytes")
    partial.rename(path)  # only complete files get the final name
    return path


def csv_to_parquet(csv_gz: Path, data_type: str, out: Path) -> int:
    """Convert one Tardis CSV to Parquet with fixed types, keeping row order. Returns the row count.

    DuckDB streams the gzip file, so a multi-gigabyte file does not need to fit in memory.
    Constant columns (exchange, symbol) are dropped; `ts` is added as a UTC timestamp.
    """
    columns = COLUMNS[data_type]
    keep = [c for c in columns if c not in ("exchange", "symbol")]
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    spec = ", ".join(f"'{name}': '{kind}'" for name, kind in columns.items())
    con.execute(
        f"""
        COPY (
            SELECT make_timestamp(timestamp) AS ts, {", ".join(f'"{c}"' for c in keep)}
            FROM read_csv('{csv_gz}', header = true, columns = {{{spec}}})
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    return con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
