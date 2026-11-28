# LOB Microstructure Research

**What the order book says about the next price move, and how much a market maker loses to adverse selection.**

An experiment journal on Binance USD-M BTCUSDT perpetual futures order book data. Each question is written up as
*question → data and setup → result (with numbers) → decision*, including negative results.
No number in this README is written before the code producing it has been run.

| # | Question | Status |
|---|----------|--------|
| Q1 | Queue imbalance: does best-bid vs best-ask size predict the direction of the next mid-price move? | **yes: 67% of next moves called correctly** |
| Q2 | Microprice: does an imbalance-weighted mid predict the future mid better than the mid? | **textbook version barely; fitted version yes** |
| Q3 | Adverse selection: how much does a passive fill lose after 1 s, 10 s, 1 min, and when? | **0.5 bp, 80x the spread; less when the own queue is large** |
| Q4 | Price impact: how does the price react to trade size (Kyle's lambda, square-root law)? | **concave: impact ~ size^0.39** |

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python data/download.py --date 2026-11-01    # one free day from Tardis.dev (~0.5 GB gzipped)
uv run python data/build_book.py --date 2026-11-01  # rebuild the book, check it against Tardis
uv run python -m lob_research.experiments.questions --date 2026-11-01   # Q1-Q4 -> reports/, figures
uv run pytest
```

`notebooks/walkthrough.ipynb` shows the data, the book check, the order-level book and the results of Q1-Q4
(run the steps above first).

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

## Questions

All four use one day, **2026-11-01 (a Sunday)**, and `src/lob_research/experiments/questions.py`; every number is
in `reports/questions_2026-11-01.json`. Where a model is fitted, it is fitted on 00:00-12:00 UTC and evaluated on
12:00-24:00. Definitions (`src/lob_research/microstructure.py`, tested): mid = (bid + ask) / 2; imbalance
I = bid size / (bid size + ask size) at the best prices; book state at time t = the last published book at or
before t.

**A timing fact that shapes Q3 and Q4.** Binance publishes book changes in batches: 100% of the gaps between
book updates are 26 to 28 ms. Trades carry their own timestamps. So the book seen "just before" a trade can be
up to 28 ms old, and in a fast sweep many fills happen at prices the last published book never showed (43% of
fills, 38% of volume, are not at the last published best price). Measurements that need the book before and
after a trade are therefore taken at 0.1 s or later, and fills at the best price are separated from fills deeper
in a sweep.

### Q1: does queue imbalance predict the direction of the next mid move? **Yes, strongly.**

**Setup.** The book state every 100 ms with a one-tick spread (431,952 training and 431,823 test samples); outcome:
is the next change of the mid up or down? The median wait for it is 15.9 s. Training samples whose outcome
happens after 12:00 are dropped. Models: 50/50, the training share of up moves, P(up) = I with no fitting at
all, and P(up) per imbalance bucket (10 buckets, fitted on the morning).

| Model (test half) | Log loss | Brier score | Accuracy |
|-------------------|---------:|------------:|---------:|
| 50/50 | 0.693 | 0.250 | 46.2% |
| training share of up moves | 0.692 | 0.250 | 53.8% |
| P(up) = I, no fitting | 0.626 | 0.213 | 66.6% |
| P(up) per imbalance bucket, fitted | **0.608** | **0.210** | **66.6%** |

![calibration](reports/figures/q1_calibration.png)

**Decision.** Confirmed: the side with less size at the best price is the one that runs out first, so the
imbalance calls two thirds of next mid moves correctly with no fitting at all. The raw imbalance is
overconfident at the extremes: when I is around 0.05, 17% of next moves are up, not 5%; around 0.95, 86%. The fitted
buckets fix this. For a market maker this is a signal for which quote is about to be run over (Q3), not a
trading signal on its own: project A showed that edges of this size are far below a taker's costs.

### Q2: is the microprice a better forecast of the future mid than the mid? **The textbook one barely; a fitted one yes.**

**Setup.** Same 100 ms states. Forecast the mid 1, 10 and 60 s ahead with (a) the mid, (b) the textbook
microprice (ask x bid size + bid x ask size) / (bid size + ask size), and (c) a fitted microprice: mid plus the
average future mid change for that imbalance bucket, learned on the morning. Loss: squared error in ticks;
Diebold-Mariano test against the mid (Newey-West, lags = overlap of the forecast windows).

| Horizon | RMSE of mid (ticks) | Textbook microprice: MSE vs mid | DM t | Fitted microprice: MSE vs mid | DM t |
|--------:|-------------------:|-----------------:|-----:|-----------------:|-----:|
| 1 s | 22.6 | -0.37% | -34.9 | **-2.8%** | -21.8 |
| 10 s | 80.8 | -0.15% | -20.0 | **-4.8%** | -11.4 |
| 60 s | 210.6 | -0.04% | -7.2 | **-1.9%** | -3.9 |

**Decision.** Both are significantly better than the mid, but the textbook microprice gains almost nothing: with
a one-tick spread it can sit at most half a tick (0.05 USDT) from the mid, while the mid moves 22.6 ticks
(2.3 USDT) per second on average. The fitted version learns that an extreme imbalance is followed by a move of
several ticks, not half a tick (in training: about 6 to 7 ticks within 1 s, about 30 within 10 s), and cuts the
error by up to 4.8%. For a fair-value estimate on BTCUSDT, the microprice has to be estimated from data rather
than taken from the formula.

### Q3: how much does a resting order lose after it is filled? **About 0.5 bp, 80 times what the spread pays.**

**Setup.** Every one of the 1,190,743 fills, seen from the resting (maker) order. Markout after h seconds =
maker side x (mid at t + h - fill price) / fill price, in bp, weighted by size. This is the maker's profit
before fees if the position were valued at the mid h seconds later. Book state for conditioning: the last
published book before the trade.

| Fills | Number | Volume (BTC) | Fill price vs mid | 0.1 s | 1 s | 10 s | 60 s |
|-------|-------:|-------------:|------------------:|------:|----:|-----:|-----:|
| at the best price | 683,649 | 33,957 | +0.007 bp | -0.32 | -0.43 | -0.53 | -0.55 |
| deeper in a sweep | 507,094 | 20,712 | +1.73 bp | -1.03 | -0.97 | -1.28 | -0.98 |

A maker quoting at the best price earns half a tick, 0.007 bp, and loses 0.3 to 0.55 bp to the price moving
against it afterwards: **adverse selection is about 80 times the spread.** On top comes the 2 bp maker fee of a
regular Binance account, so a regular user loses about 2.5 bp per fill. Fills deep in a sweep get a much better
price but are filled exactly when the price is running through them, and lose 1 to 1.3 bp.

When is a fill at the best price less toxic? By the maker's own share of the size at the best bid and ask:

| Own-side share | Fills | 1 s | 10 s | 60 s |
|----------------|------:|----:|-----:|-----:|
| 0.0-0.2 (own queue thin) | 229,640 | -0.46 | -0.72 | -0.84 |
| 0.2-0.4 | 154,704 | -0.40 | -0.56 | -0.68 |
| 0.4-0.6 | 145,979 | -0.40 | -0.54 | -0.50 |
| 0.6-0.8 | 93,935 | -0.43 | -0.44 | -0.56 |
| 0.8-1.0 (own queue thick) | 59,391 | -0.46 | **-0.24** | **+0.09** |

and by fill size: fills above 1 BTC lose 0.85 bp after 10 s, fills below 0.01 BTC 0.37 bp.

![markouts](reports/figures/q3_markouts.png)

**Decision.** Passive quoting at the best price of BTCUSDT does not pay for a regular account: the spread is
worth 0.007 bp, adverse selection about 0.5 bp, the fee 2 bp. It can only work with maker rebates. The data also
say when to step back: a fill while the own queue is thin relative to the other side is three times as toxic at
10 s (-0.72 vs -0.24 bp) as one while it is thick, which is Q1 seen from the maker's side (a thin queue is the one
about to be run over). Large incoming orders are the most toxic.

Standard errors (at most 0.013 bp in the two tables) treat fills as independent; fills from one market
order are not, so they are too small and only the large differences above should be read as real.

### Q4: how does the price react to order size? **Concave: about size^0.39.**

**Setup.** (a) Kyle's lambda: for each of the 1,440 minutes, regress the mid change (bp) on net taker volume
(buy minus sell, BTC). (b) Single market orders: fills with the same timestamp and aggressor side are one order
(334,274 orders); impact = order sign x (mid 0.1 s later - mid before) in bp, averaged by size bucket.

**Result.** Lambda = 0.031 bp per BTC of net taker volume per minute (R² = 0.40): 100 BTC of net buying in a
minute goes with about +3 bp. For single orders the impact rises from 0.03 bp (0.003 BTC) to 0.36 bp (1.4 BTC);
a straight line on log-log scale has slope 0.39, so doubling an order raises its impact by about 30%, not 100%.
The smallest bucket (mostly 0.001 BTC orders) has a slightly negative impact (-0.009 bp).

![impact](reports/figures/q4_impact.png)

**Decision.** Impact is clearly concave in size, in the direction of the square-root law, but this is not a test
of it: the law is about large orders split and executed over time (metaorders), and the data have no trader
ids to rebuild them. What is measured is the impact of single market orders 0.1 s later.

## Limitations and next steps

- **One day, one instrument, a Sunday.** Free Tardis data is the first day of each month; weekday liquidity
  and other contracts may differ. Next: repeat on several first-of-month days.
- **Book published every 26-28 ms.** Trades within a batch cannot be placed exactly in the book; analyses
  avoid the first 0.1 s after a trade for that reason.
- **No order ids.** Markouts average over all queue positions; a new order joins the back of the queue and is
  filled later and more selectively than the average. A queue-position simulation needs order-level data
  (NASDAQ ITCH / LOBSTER); the order-level book here is ready for it.
- **Fees.** The 2 bp maker fee is the regular-user rate; market makers on rebate programs pay less or
  receive a rebate, which changes the conclusion of Q3 but not the size of adverse selection.
- **Missing fills.** Compared with Binance's own trade archive, Tardis has 214 fewer fills on this day
  (0.02%, 0.010 BTC).

