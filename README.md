# LOB Microstructure Research

**What the order book says about the next price move, and how much a market maker loses to adverse selection.**

An experiment journal on Binance USD-M BTCUSDT perpetual futures order book data. Each question is written up as
*question → data and setup → result (with numbers) → decision*, including negative results.
No number in this README is written before the code producing it has been run.

| # | Question | Status |
|---|----------|--------|
| Q1 | Queue imbalance: does best-bid vs best-ask size predict the direction of the next mid-price move? | not started |
| Q2 | Microprice: does an imbalance-weighted mid predict the future mid better than the mid? | not started |
| Q3 | Adverse selection: how much does a passive fill lose after 1 s, 10 s, 1 min, and when? | not started |
| Q4 | Price impact: how does the price react to trade size (Kyle's lambda, square-root law)? | optional |

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python data/download.py --date 2026-11-01    # one free day from Tardis.dev (~0.5 GB gzipped)
uv run python data/build_book.py --date 2026-11-01  # rebuild the book, check it against Tardis
uv run pytest
```

## Data

Source: [Tardis.dev](https://tardis.dev) normalised CSV datasets for `binance-futures` (the first day of each
month is free without an API key). Tardis records Binance's `depth@0ms` WebSocket stream with sequence-number
checks and REST snapshots of the top 1,000 levels.

| Data type | What it is | Used for |
|-----------|------------|----------|
| `incremental_book_L2` | every change of a price level's total size | rebuilding the order book |
| `book_snapshot_25` | top 25 levels after each change | checking our reconstruction |
| `quotes` | best bid / ask after each change | cross-check, fast top-of-book |
| `trades` | every trade with the aggressor side | Q3, Q4 |

Why not LOBSTER (NASDAQ, with individual order ids): its free samples are no longer public; access now
requires a university subscription or proof of buying the accompanying book. Binance publishes price levels,
not individual orders, so the per-order book structure is implemented and tested on synthetic messages only.

## Rebuilding the order book

**Data (BTCUSDT, 2026-11-01).** 79,438,130 price-level updates at 3,242,441 distinct exchange timestamps,
1,190,743 trades, price between 77,462 and 78,388 USDT. The spread is one tick (0.1 USDT) in 99.96% of the
1,439,837 best bid/ask changes, so the mid price moves only when a whole best level is used up or cancelled.

**Data structure** (`src/lob_research/ladder.py`). A price ladder: BTCUSDT prices move in 0.1 USDT ticks,
so each side of the book is an array indexed by tick, and an update is one array write. The best bid and
ask are tracked as indices and rescanned only when the best level empties. Prices are integer ticks: a test
with float prices as dictionary keys failed because `100.1 + 0.1 * 2` is `100.30000000000001`, not `100.3`.
The replay is compiled with Numba and reads the day in 10 M-row chunks, carrying the book between chunks,
so memory stays bounded.

**Check against independent output.** Tardis computes its own top-25 snapshots and best quotes from the same
feed. Every 100th snapshot (20,714 of them) and every quote (1,439,837) were compared with our book at the
same timestamp:

| Check | Compared | Exact match |
|-------|---------:|------------:|
| top 25 levels per side vs `book_snapshot_25` | 20,714 | 100% |
| best bid/ask price and size vs `quotes` | 1,439,837 | 100% |
| crossed book (best bid ≥ best ask) | 3,242,441 event times | 0 occurrences |

The whole day replays in about 2 seconds. Unit tests compare the ladder with a deliberately simple
sorted-dictionary book on 20,000 random updates, split into many chunks.

**Order-level book** (`src/lob_research/order_book.py`). For feeds that publish individual orders
(NASDAQ ITCH, LOBSTER): a map from order id to order, and per price a FIFO queue (an insertion-ordered dict),
so add, cancel and partial cancel are O(1) and executions fill the front of the queue first. Binance does not
publish order ids, so this is tested on synthetic messages only (price-time priority, cancels from the middle
of a queue, 20,000 random adds and cancels against independently tracked level sizes).

## Limitations and next steps

*To be filled in.*
