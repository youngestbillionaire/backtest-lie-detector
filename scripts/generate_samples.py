"""Generate the committed sample datasets in examples/.

Both datasets are SYNTHETIC. They are not real market data or real track records.

* clean_trades.csv  : a plausible, honest-looking trade list (costs, exit dates,
                      losers, delisted symbols, signals before entry).
* lying_trades.csv  : a trade list built to lie (lookahead, zero costs, winners
                      only, all symbols alive, smooth curve).

Run:  python scripts/generate_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples"
sys.path.insert(0, str(ROOT / "src"))

CLEAN_SEED = 18
LYING_SEED = 7


def _bdays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def generate_clean(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trades, benchmark) for the honest sample."""
    rng = np.random.default_rng(seed)
    days = _bdays("2020-01-02", "2024-12-31")
    symbols = [f"SYM{i:02d}" for i in range(1, 46)]
    edges = np.clip(rng.normal(0.0078, 0.009, len(symbols)), -0.015, 0.035)
    edges = edges - edges.mean() + 0.0078
    delisted = set(rng.choice(len(symbols), size=10, replace=False).tolist())

    rows: list[dict[str, object]] = []
    for i, symbol in enumerate(symbols):
        n_trades = int(rng.integers(6, 16))
        if i in delisted:
            # Delisted names stop trading in 2021..2023 and never trade again.
            stop_idx = int(rng.integers(240, len(days) - 260))
            idx = np.sort(rng.choice(np.arange(30, stop_idx), size=n_trades, replace=False))
        else:
            # Live names keep trading to the end: force the last trade into the final 4% of days.
            idx = rng.choice(np.arange(30, len(days) - 25), size=n_trades - 1, replace=False)
            idx = np.sort(np.append(idx, int(rng.integers(int(len(days) * 0.96), len(days) - 1))))
        for j in idx:
            entry_day = days[int(j)]
            signal_day = entry_day - pd.Timedelta(days=int(rng.integers(1, 4)))
            exit_day = min(entry_day + pd.Timedelta(days=int(rng.integers(2, 15))), days[-1] + pd.Timedelta(days=10))
            gross = float(edges[i] + rng.normal(0.0, 0.052))
            entry = round(float(rng.uniform(18, 260)), 2)
            exit_price = round(entry * (1.0 + gross), 2)
            quantity = int(max(1, round(rng.uniform(5_000, 20_000) / entry)))
            cost = round(2 * 0.0010 * entry * quantity, 2)  # 10 bps per side
            rows.append(
                {
                    "date": entry_day.date().isoformat(),
                    "symbol": symbol,
                    "entry_price": entry,
                    "exit_price": exit_price,
                    "quantity": quantity,
                    "signal_date": signal_day.date().isoformat(),
                    "exit_date": exit_day.date().isoformat(),
                    "cost": cost,
                }
            )
    trades = pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)

    bench_days = _bdays("2019-01-02", "2025-01-15")
    bench_returns = rng.normal(0.00045, 0.010, len(bench_days))
    benchmark = pd.DataFrame({"date": bench_days.date, "return": np.round(bench_returns, 6)})
    return trades, benchmark


def generate_lying(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trades, benchmark) for the deliberately lying sample."""
    rng = np.random.default_rng(seed)
    days = _bdays("2021-01-04", "2023-12-29")
    symbols = [f"STK{i:02d}" for i in range(1, 26)]

    rows: list[dict[str, object]] = []
    for symbol in symbols:
        # 60 trades per symbol; the last one is forced into the final week so that
        # every symbol is still "alive" at the end of the sample.
        idx = rng.integers(1, len(days) - 5, size=59)
        idx = np.append(idx, len(days) - 1 - int(rng.integers(0, 5)))
        if symbol == symbols[0]:
            idx[0] = 1  # the first trade is always on the second business day of the sample
        for j in sorted(int(x) for x in idx):
            entry_day = days[j]
            draw = rng.random()
            if draw < 0.60:
                signal_day = entry_day + pd.Timedelta(days=int(rng.integers(1, 4)))  # signal after entry
            elif draw < 0.90:
                signal_day = entry_day  # same-day close signal and fill
            else:
                signal_day = entry_day - pd.Timedelta(days=1)
            # Never a losing trade: tiny grains most of the time, rare big wins.
            gross = float(rng.uniform(0.010, 0.060)) if rng.random() < 0.05 else float(rng.uniform(0.0002, 0.0008))
            entry = round(float(rng.uniform(18, 260)), 2)
            exit_price = round(entry * (1.0 + gross), 2)
            quantity = int(max(1, round(rng.uniform(5_000, 20_000) / entry)))
            rows.append(
                {
                    "date": entry_day.date().isoformat(),
                    "symbol": symbol,
                    "entry_price": entry,
                    "exit_price": exit_price,
                    "quantity": quantity,
                    "signal_date": signal_day.date().isoformat(),
                }
            )
    trades = pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)

    # Benchmark: falls into early 2021 (the strategy "starts" at that bottom), then rises.
    start = days[1]  # the first trade date
    bench_days = _bdays("2020-01-02", "2024-01-15")
    rally_end = start + pd.Timedelta(days=45)
    drift = np.full(len(bench_days), 0.0008)
    drift[(bench_days >= pd.Timestamp("2020-03-02")) & (bench_days <= start)] = -0.0022
    drift[(bench_days > start) & (bench_days <= rally_end)] = 0.0035
    bench_returns = drift + rng.normal(0.0, 0.004, len(bench_days))
    benchmark = pd.DataFrame({"date": bench_days.date, "return": np.round(bench_returns, 6)})
    return trades, benchmark


def write_all(clean_seed: int = CLEAN_SEED, lying_seed: int = LYING_SEED) -> None:
    """Write the four sample CSVs into examples/."""
    OUT.mkdir(parents=True, exist_ok=True)
    clean_trades, clean_bench = generate_clean(clean_seed)
    lying_trades, lying_bench = generate_lying(lying_seed)
    clean_trades.to_csv(OUT / "clean_trades.csv", index=False)
    clean_bench.to_csv(OUT / "clean_benchmark.csv", index=False)
    lying_trades.to_csv(OUT / "lying_trades.csv", index=False)
    lying_bench.to_csv(OUT / "lying_benchmark.csv", index=False)


if __name__ == "__main__":
    write_all()
    for name in ("clean_trades.csv", "clean_benchmark.csv", "lying_trades.csv", "lying_benchmark.csv"):
        frame = pd.read_csv(OUT / name)
        print(f"{name}: {len(frame)} rows, {list(frame.columns)}")
