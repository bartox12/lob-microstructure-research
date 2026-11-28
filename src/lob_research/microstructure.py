"""Turn the rebuilt book and the trades into samples for Q1-Q4.

Definitions (b = best bid, a = best ask, qb / qa = sizes resting there):
    mid        (b + a) / 2
    imbalance  I = qb / (qb + qa), between 0 (all size on the ask) and 1 (all on the bid)
    microprice mid weighted by the opposite queue: (a * qb + b * qa) / (qb + qa)
               = mid + spread * (I - 1/2). With a big bid queue the next trade is more
               likely to lift the thin ask, so the "fair" price sits closer to the ask.

"Book at time t" always means the book after the last event at or before t
(an as-of join), so a sample never uses information from after t.

Timing caveat: Binance publishes book changes in batches every 26-28 ms, while
trades carry their own timestamps. The book seen "just before" a trade can
therefore be up to ~28 ms old, and fills deep inside a fast sweep happen at
prices the last published book never showed. Markouts start at 0.1 s for that reason.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

TICK = 0.1


def add_top_of_book_fields(book: pl.DataFrame) -> pl.DataFrame:
    b, a = pl.col("bid_price_0"), pl.col("ask_price_0")
    qb, qa = pl.col("bid_size_0"), pl.col("ask_size_0")
    book = book.with_columns(
        mid=(b + a) / 2,
        spread_ticks=((a - b) / TICK).round().cast(pl.Int32),
        imbalance=qb / (qb + qa),
        microprice=(a * qb + b * qa) / (qb + qa),
    )
    # Direction of the NEXT mid change after each event: +1 up, -1 down.
    # d[i] = sign(mid[i+1] - mid[i]), empty when unchanged; filling empties from below
    # gives every row the direction of the first change that follows it.
    step = (pl.col("mid").shift(-1) - pl.col("mid")).sign()
    return book.with_columns(
        next_move=pl.when(step != 0).then(step).fill_null(strategy="backward"),
        next_move_ts=pl.when(step != 0).then(pl.col("ts").shift(-1)).fill_null(strategy="backward"),
    )


def states_at(book: pl.DataFrame, times: pl.Series) -> pl.DataFrame:
    """Book state as of each time in `times` (sorted). Columns of the book, plus `t`."""
    grid = pl.DataFrame({"t": times}).sort("t")
    return grid.join_asof(book, left_on="t", right_on="ts", strategy="backward")


def time_grid(book: pl.DataFrame, every_ms: int) -> pl.Series:
    start, end = book["ts"].min(), book["ts"].max()
    return pl.datetime_range(start, end, timedelta(milliseconds=every_ms), eager=True, time_unit="us").alias("t")


def future_mid(book: pl.DataFrame, times: pl.Series, horizon_s: float) -> pl.Series:
    """Mid at time + horizon for each time (as-of join on the shifted times)."""
    shifted = pl.DataFrame({"t": times + timedelta(seconds=horizon_s), "row": range(len(times))}).sort("t")
    joined = shifted.join_asof(book.select("ts", "mid"), left_on="t", right_on="ts", strategy="backward")
    return joined.sort("row")["mid"]


def passive_fills(trades: pl.DataFrame, book: pl.DataFrame, horizons_s: list[float]) -> pl.DataFrame:
    """One row per fill, seen from the resting (maker) order that got filled.

    maker_side = +1 if the maker bought (the aggressor sold), -1 if the maker sold.
    The book state is taken strictly BEFORE the trade's timestamp, because the
    book update caused by the trade carries the same timestamp.
    markout_h (in bp of the price) = maker_side * (mid at t+h - fill price) / price:
    what the maker's position is worth h seconds later, before fees. Compared with the
    fill price, not the earlier mid, so the up-to-28 ms book delay does not bias it.
    """
    fills = (
        trades.select("ts", "price", "amount", maker_side=pl.when(pl.col("side") == "sell").then(1).otherwise(-1))
        .sort("ts")
        .join_asof(
            book.select("ts", "mid", "spread_ticks", "imbalance", "bid_price_0", "ask_price_0"),
            on="ts", strategy="backward", allow_exact_matches=False,
        )
        .drop_nulls("mid")
    )
    # imbalance seen from the maker's own side: share of top-of-book size on the maker's side
    fills = fills.with_columns(
        own_side_share=pl.when(pl.col("maker_side") == 1).then(pl.col("imbalance")).otherwise(1 - pl.col("imbalance")),
        # how far the fill is from the mid of the last published book, in the maker's favour
        fill_vs_mid_bp=pl.col("maker_side") * (pl.col("mid") - pl.col("price")) / pl.col("price") * 1e4,
        # filled exactly at the best price of the last published book (a quote at the touch)
        at_touch=pl.when(pl.col("maker_side") == 1).then((pl.col("price") - pl.col("bid_price_0")).abs() < 1e-9)
        .otherwise((pl.col("price") - pl.col("ask_price_0")).abs() < 1e-9),
    )
    for h in horizons_s:
        m = future_mid(book, fills["ts"], h)
        fills = fills.with_columns(
            (pl.col("maker_side") * (m - pl.col("price")) / pl.col("price") * 1e4).alias(f"markout_{h:g}s_bp")
        )
    return fills
