"""Seeded synthetic market used to exercise the study code end to end.

Replace load_market() with loaders for real bars, events and option snapshots.
`drift_bps` plants a known post-event drift so the tests can check that the
study detects a real effect and does not invent one when drift_bps == 0.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Market:
    returns: pd.DataFrame      # sessions x symbols, simple daily returns (NaN after delisting)
    spy: pd.Series             # benchmark daily returns
    sector: pd.Series          # symbol -> sector
    liquidity: pd.Series       # symbol -> liquidity bucket 0/1/2
    events: pd.DataFrame       # symbol, first_seen (timestamp), kind ('raise'/'cut'), headline_id
    sessions: pd.DatetimeIndex
    iv: pd.Series              # symbol -> implied volatility used for option quotes
    quote_seed: int


def load_market(n_symbols=300, n_sessions=520, n_events=260, drift_bps=0.0, seed=7) -> Market:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2024-01-02", periods=n_sessions)
    syms = [f"S{i:03d}" for i in range(n_symbols)]
    sector = pd.Series(rng.integers(0, 10, n_symbols), index=syms)
    liquidity = pd.Series(rng.integers(0, 3, n_symbols), index=syms)
    beta = rng.uniform(0.6, 1.4, n_symbols)

    mkt = rng.normal(0.0004, 0.011, n_sessions)
    sec = rng.normal(0, 0.006, (n_sessions, 10))
    idio = rng.normal(0, 0.018, (n_sessions, n_symbols))
    r = beta * mkt[:, None] + sec[:, sector.values] + idio

    # survivorship: some names delist mid-sample and stay in the history up to that day
    delist = rng.random(n_symbols) < 0.08
    for j in np.where(delist)[0]:
        cut = rng.integers(n_sessions // 3, n_sessions - 30)
        r[cut, j] = -0.35
        r[cut + 1:, j] = np.nan

    # events: timestamped headlines, some after the close, some duplicated revisions
    rows = []
    for k in range(n_events):
        j = rng.integers(0, n_symbols)
        d = rng.integers(5, n_sessions - 40)
        if np.isnan(r[d, j]):
            continue
        hour = rng.choice([8, 12, 17])          # 17:00 = after the close
        ts = sessions[d] + pd.Timedelta(hours=int(hour))
        kind = rng.choice(["raise", "cut"])
        rows.append((syms[j], ts, kind, k))
        if rng.random() < 0.15:                  # a later revision of the same headline
            rows.append((syms[j], ts + pd.Timedelta(days=2), kind, k))
        # plant drift over the 20 sessions after the first tradable session
        entry = d + (2 if hour >= 16 else 1)
        sign = 1 if kind == "raise" else -1
        end = min(entry + 20, n_sessions)
        r[entry:end, j] = r[entry:end, j] + sign * drift_bps / 1e4
    events = pd.DataFrame(rows, columns=["symbol", "first_seen", "kind", "headline_id"])

    returns = pd.DataFrame(r, index=sessions, columns=syms)
    spy = pd.Series(mkt, index=sessions, name="SPY")
    iv = pd.Series(rng.uniform(0.25, 0.6, n_symbols), index=syms)
    return Market(returns, spy, sector, liquidity, events, sessions, iv, seed)
