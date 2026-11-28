"""Q1-Q4 on one day of BTCUSDT perpetual order book data.

    uv run python -m lob_research.experiments.questions --date 2026-11-01

Q1 queue imbalance -> direction of the next mid move
Q2 microprice vs mid as a forecast of the future mid
Q3 markouts of passive fills (adverse selection)
Q4 price impact of order flow (Kyle's lambda) and of single market orders (size exponent)

Out-of-sample split: fit on the first 12 hours (UTC), evaluate on the last 12.
Writes reports/questions_<date>.json and figures.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from lob_research.microstructure import add_top_of_book_fields, future_mid, passive_fills, states_at, time_grid
from lob_research.plotting import plot_calibration, plot_impact, plot_markouts
from lob_research.stats import diebold_mariano, log_loss

ROOT = Path(__file__).resolve().parents[3]
GRID_MS = 100
HORIZONS_Q2 = [1, 10, 60]
HORIZONS_Q3 = [0.1, 1, 10, 60]  # seconds; the book is published every 26-28 ms
MAKER_FEE_BP = 2.0  # Binance USD-M regular user maker fee, 0.02%
BINS = np.linspace(0, 1, 11)


def bin_of(x: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(x, BINS) - 1, 0, len(BINS) - 2)


def q1(states: pl.DataFrame, split: datetime) -> dict:
    s = states.filter((pl.col("spread_ticks") == 1) & pl.col("next_move").is_not_null())
    train = s.filter(pl.col("next_move_ts") < split)  # purged: the outcome is known before the split
    test = s.filter(pl.col("t") >= split)
    y_tr, y_te = (train["next_move"] == 1).to_numpy(), (test["next_move"] == 1).to_numpy()
    i_tr, i_te = train["imbalance"].to_numpy(), test["imbalance"].to_numpy()
    p_bin = np.array([y_tr[bin_of(i_tr) == b].mean() for b in range(len(BINS) - 1)])
    models = {
        "50/50": np.full(len(y_te), 0.5),
        "base rate (train)": np.full(len(y_te), y_tr.mean()),
        "P(up) = imbalance (no fitting)": i_te,
        "binned imbalance (fitted on train)": p_bin[bin_of(i_te)],
    }
    out = {name: {"log_loss": log_loss(y_te, p), "brier": float(np.mean((p - y_te) ** 2)),
                  "accuracy": float(np.mean((p > 0.5) == y_te))} for name, p in models.items()}
    calib = [
        {"bin": f"{BINS[b]:.1f}-{BINS[b + 1]:.1f}", "n_test": int((bin_of(i_te) == b).sum()),
         "mean_imbalance": float(i_te[bin_of(i_te) == b].mean()), "p_up_train": float(p_bin[b]),
         "p_up_test": float(y_te[bin_of(i_te) == b].mean())}
        for b in range(len(BINS) - 1)
    ]
    wait = (test["next_move_ts"] - test["t"]).dt.total_milliseconds().to_numpy() / 1000
    return {"train": len(train), "test": len(test), "share_up_test": float(y_te.mean()),
            "median_seconds_to_next_move": float(np.median(wait)), "models": out, "calibration": calib}


def q2(states: pl.DataFrame, book: pl.DataFrame, split: datetime) -> dict:
    s = states.filter(pl.col("spread_ticks") == 1)
    out = {}
    for h in HORIZONS_Q2:
        fut = future_mid(book, s["t"], h).to_numpy()
        mid, micro, imb = s["mid"].to_numpy(), s["microprice"].to_numpy(), s["imbalance"].to_numpy()
        t = s["t"].to_numpy()
        train = t + np.timedelta64(h, "s") < np.datetime64(split)
        test = t >= np.datetime64(split)
        change = fut - mid
        # fitted microprice: mid + average future change per imbalance bin, learned on train
        g = np.array([change[train & (bin_of(imb) == b)].mean() for b in range(len(BINS) - 1)])
        preds = {"mid": mid, "microprice": micro, "fitted microprice": mid + g[bin_of(imb)]}
        loss = {k: ((fut - p) / 0.1)[test] ** 2 for k, p in preds.items()}  # squared error in ticks^2
        lags = int(h * 1000 / GRID_MS)
        res = {}
        for k, l in loss.items():
            t_dm, p_dm = (None, None) if k == "mid" else diebold_mariano(l, loss["mid"], lags)
            res[k] = {"mse_ticks2": float(l.mean()), "mse_reduction_vs_mid_pct": float(100 * (1 - l.mean() / loss["mid"].mean())),
                      "dm_vs_mid_t": t_dm, "dm_vs_mid_p": p_dm}
        res["fitted_shift_ticks_by_bin"] = [float(x / 0.1) for x in g]
        out[f"{h}s"] = res
    return out


def q3(fills: pl.DataFrame) -> dict:
    def summary(df: pl.DataFrame) -> dict:
        w = df["amount"].to_numpy()
        row = {"fills": df.height, "volume_btc": float(w.sum()),
               "fill_vs_mid_bp": float(np.average(df["fill_vs_mid_bp"].to_numpy(), weights=w))}
        for h in HORIZONS_Q3:
            m = df[f"markout_{h:g}s_bp"].to_numpy()
            ok = ~np.isnan(m)
            row[f"markout_{h:g}s_bp"] = float(np.average(m[ok], weights=w[ok]))
            row[f"markout_{h:g}s_se_bp"] = float(np.std(m[ok]) / np.sqrt(ok.sum()))
        row["net_of_maker_fee_60s_bp"] = row["markout_60s_bp"] - MAKER_FEE_BP
        return row

    touch = fills.filter(pl.col("at_touch"))
    share_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    by_share = {}
    for lo, hi in zip(share_bins[:-1], share_bins[1:]):
        part = touch.filter((pl.col("own_side_share") >= lo) & (pl.col("own_side_share") < hi))
        by_share[f"{lo:.1f}-{min(hi, 1):.1f}"] = summary(part)
    size_bins = [0, 0.01, 0.1, 1, 1e9]
    by_size = {}
    for lo, hi in zip(size_bins[:-1], size_bins[1:]):
        part = touch.filter((pl.col("amount") > lo) & (pl.col("amount") <= hi))
        by_size[f"{lo:g}-{hi:g} BTC" if hi < 1e9 else f">{lo:g} BTC"] = summary(part)
    return {
        "maker_fee_bp": MAKER_FEE_BP,
        "all": summary(fills),
        "at_touch": summary(touch),
        "deeper_in_sweep": summary(fills.filter(~pl.col("at_touch"))),
        "at_touch_spread_1_tick": summary(touch.filter(pl.col("spread_ticks") == 1)),
        "at_touch_spread_wider": summary(touch.filter(pl.col("spread_ticks") > 1)),
        "by_own_side_share": by_share,
        "by_fill_size": by_size,
    }


def q4(trades: pl.DataFrame, book: pl.DataFrame) -> dict:
    # Kyle's lambda: 1-minute mid change vs net taker volume in that minute
    signed = trades.with_columns(signed=pl.when(pl.col("side") == "buy").then(pl.col("amount")).otherwise(-pl.col("amount")))
    minute = signed.group_by_dynamic("ts", every="1m").agg(net_btc=pl.col("signed").sum())
    mids = states_at(book, minute["ts"] + timedelta(minutes=1)).select("t", "mid")
    starts = states_at(book, minute["ts"]).select("mid")
    x = minute["net_btc"].to_numpy()
    y = ((mids["mid"].to_numpy() - starts["mid"].to_numpy()) / starts["mid"].to_numpy()) * 1e4
    ok = ~np.isnan(y)
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    r2 = 1 - np.sum((y[ok] - A @ coef) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)

    # single market orders: fills with the same timestamp and side are one aggressive order
    orders = signed.group_by(["ts", "side"], maintain_order=True).agg(size=pl.col("amount").sum())
    orders = orders.sort("ts")
    sign = np.where(orders["side"].to_numpy() == "buy", 1.0, -1.0)
    before = orders.join_asof(book.select("ts", "mid"), on="ts", strategy="backward",
                              allow_exact_matches=False)["mid"].to_numpy()
    # the book is published every 26-28 ms, so look 0.1 s later for the order's own effect
    after = future_mid(book, orders["ts"], 0.1).to_numpy()
    impact = sign * (after - before) / before * 1e4
    size = orders["size"].to_numpy()
    edges = np.unique(np.quantile(size, np.linspace(0, 1, 11)))  # many orders are exactly 0.001 BTC: merge equal edges
    buckets = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        lower = size >= lo if i == 0 else size > lo  # each order in exactly one bucket
        m = lower & (size <= hi) & ~np.isnan(impact)
        buckets.append({"size_btc_mean": float(size[m].mean()), "impact_bp_mean": float(impact[m].mean()), "n": int(m.sum())})
    pos = [b for b in buckets if b["impact_bp_mean"] > 0]
    slope = np.polyfit(np.log([b["size_btc_mean"] for b in pos]), np.log([b["impact_bp_mean"] for b in pos]), 1)[0]
    return {
        "kyle_lambda_bp_per_btc": float(coef[1]), "kyle_r2": float(r2), "minutes": int(ok.sum()),
        "market_orders": len(orders), "share_moving_mid_within_0.1s_pct": float(100 * np.mean(np.abs(after - before) > 1e-9)),
        "impact_by_size_decile": buckets, "log_log_slope": float(slope),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()
    book = add_top_of_book_fields(pl.read_parquet(
        ROOT / "data" / "derived" / f"{args.symbol}_{args.date}_book.parquet",
        columns=["ts", "bid_price_0", "bid_size_0", "ask_price_0", "ask_size_0"],
    ))
    trades = pl.read_parquet(ROOT / "data" / "parquet" / "trades" / args.symbol / f"{args.date}.parquet",
                             columns=["ts", "side", "price", "amount"])
    split = datetime(args.date.year, args.date.month, args.date.day, 12)
    states = states_at(book, time_grid(book, GRID_MS))

    results = {"date": str(args.date), "grid_ms": GRID_MS, "split": str(split)}
    results["q1"] = q1(states, split)
    print("Q1 done", flush=True)
    results["q2"] = q2(states, book, split)
    print("Q2 done", flush=True)
    fills = passive_fills(trades, book, HORIZONS_Q3)
    results["q3"] = q3(fills)
    print("Q3 done", flush=True)
    results["q4"] = q4(trades, book)
    print("Q4 done", flush=True)

    figures = ROOT / "reports" / "figures"
    plot_calibration(results["q1"]["calibration"], figures / "q1_calibration.png")
    plot_markouts(results["q3"], HORIZONS_Q3, figures / "q3_markouts.png")
    plot_impact(results["q4"]["impact_by_size_decile"], figures / "q4_impact.png")
    out = ROOT / "reports" / f"questions_{args.date}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
