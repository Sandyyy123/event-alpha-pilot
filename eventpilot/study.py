"""Pre-registered event study: guidance raises (long) and cuts (short), shares vs options.

Every rule lives in prereg.json and is hashed before any performance is computed.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Market

CLOSE_HOUR = 16


# ---------- timing -------------------------------------------------------------------------
def dedupe(events: pd.DataFrame) -> pd.DataFrame:
    """Keep the first time each headline was seen; later revisions are dropped."""
    ev = events.sort_values("first_seen").drop_duplicates(["symbol", "headline_id"], keep="first")
    return ev.reset_index(drop=True)


def entry_close_index(first_seen: pd.Timestamp, sessions: pd.DatetimeIndex) -> int:
    """Index of the first session close that happens strictly after the headline was first seen."""
    closes = sessions + pd.Timedelta(hours=CLOSE_HOUR)
    i = int(np.searchsorted(closes.values, first_seen.to_datetime64(), side="right"))
    return i


# ---------- equity trades --------------------------------------------------------------------
def equity_trades(mkt: Market, ev: pd.DataFrame, p: dict) -> pd.DataFrame:
    H, n = p["holding_sessions"], len(mkt.sessions)
    side_cost = (p["commission_bps"] + p["slippage_bps"]) / 1e4
    rows = []
    for e in ev.itertuples():
        i = entry_close_index(e.first_seen, mkt.sessions)
        if i + H >= n:
            rows.append(dict(symbol=e.symbol, kind=e.kind, first_seen=e.first_seen, skipped="window past data end"))
            continue
        path = mkt.returns[e.symbol].iloc[i + 1:i + 1 + H]
        if path.isna().all():
            rows.append(dict(symbol=e.symbol, kind=e.kind, first_seen=e.first_seen, skipped="not listed at entry"))
            continue
        gross = float((1 + path.fillna(0)).prod() - 1)        # delisting loss kept, then cash
        spy = float((1 + mkt.spy.iloc[i + 1:i + 1 + H]).prod() - 1)
        side = 1 if e.kind == "raise" else -1
        borrow = 0.0 if side == 1 else p["borrow_bps_per_year"] / 1e4 * H / 252
        net = side * gross - 2 * side_cost - borrow
        rows.append(dict(symbol=e.symbol, kind=e.kind, first_seen=e.first_seen,
                         entry_date=mkt.sessions[i], exit_date=mkt.sessions[i + H], side=side,
                         gross=gross, net=net, spy=spy, net_excess=net - side * spy,
                         borrow_label="hypothetical (no historical borrow data)" if side == -1 else "",
                         skipped=""))
    return pd.DataFrame(rows)


def matched_random(mkt: Market, trades: pd.DataFrame, ev: pd.DataFrame, p: dict, rng) -> np.ndarray:
    """Mean excess return of random stocks matched by date, sector and liquidity, B draws."""
    H = p["holding_sessions"]
    t = trades[trades.skipped == ""]
    event_idx = {(s, mkt.sessions.get_loc(d)) for s, d in zip(t.symbol, t.entry_date)}
    pools = []
    for r in t.itertuples():
        i = mkt.sessions.get_loc(r.entry_date)
        alive = mkt.returns.iloc[i + 1].notna()
        same = (mkt.sector == mkt.sector[r.symbol]) & (mkt.liquidity == mkt.liquidity[r.symbol]) & alive
        cand = [s for s in same[same].index if s != r.symbol and (s, i) not in event_idx]
        win = (1 + mkt.returns[cand].iloc[i + 1:i + 1 + H].fillna(0)).prod() - 1
        spy = float((1 + mkt.spy.iloc[i + 1:i + 1 + H]).prod() - 1)
        pools.append(r.side * (win.values - spy))
    draws = np.array([np.mean([rng.choice(pl) for pl in pools if len(pl)]) for _ in range(p["random_draws"])])
    return draws


# ---------- options --------------------------------------------------------------------------
def _bs(S, K, T, vol, call):
    if T <= 0:
        return max(S - K, 0) if call else max(K - S, 0)
    d1 = (math.log(S / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S * N(d1) - K * N(d2) if call else K * N(-d2) - S * N(-d1)


def option_trades(mkt: Market, trades: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Rule: buy the nearest-to-money call (raise) or put (cut) with 30-45 days to expiry.
    Entry at the ask, exit at the bid, whole contracts, premium capped per position."""
    H, rows = p["holding_sessions"], []
    for r in trades[trades.skipped == ""].itertuples():
        key = int(hashlib.sha256(f"{r.symbol}|{r.entry_date}".encode()).hexdigest()[:8], 16)
        q = np.random.default_rng([mkt.quote_seed, key])
        i = mkt.sessions.get_loc(r.entry_date)
        px = 100 * (1 + mkt.returns[r.symbol].iloc[:i + 1].fillna(0)).prod()
        px_exit = px * (1 + r.gross)
        call = r.side == 1
        K, dte, vol = round(px), 38, float(mkt.iv[r.symbol])
        base = dict(symbol=r.symbol, kind=r.kind, entry_date=r.entry_date,
                    contract=f"{r.symbol} {'C' if call else 'P'}{K} {dte}DTE")
        u = q.random()
        if u < p["quote_missing_rate"]:
            rows.append({**base, "skipped": "no quote at entry"}); continue
        if u < p["quote_missing_rate"] + p["quote_stale_rate"]:
            rows.append({**base, "skipped": "entry quote older than 30 min"}); continue
        mid = _bs(px, K, dte / 365, vol, call)
        half = max(0.05, p["option_half_spread_pct"] * mid)
        ask = mid + half
        qty = int(p["max_premium"] // (ask * 100))
        if qty == 0:
            rows.append({**base, "ask": ask, "skipped": "one contract exceeds premium cap"}); continue
        mid_x = _bs(px_exit, K, (dte - H * 365 / 252) / 365, vol, call)
        bid = max(mid_x - max(0.05, p["option_half_spread_pct"] * mid_x), 0.0)
        fees = 2 * qty * p["option_commission"]
        pnl = qty * 100 * (bid - ask) - fees
        rows.append({**base, "ask": ask, "bid_exit": bid, "qty": qty, "premium": qty * 100 * ask,
                     "pnl": pnl, "ret": pnl / (qty * 100 * ask), "skipped": ""})
    return pd.DataFrame(rows)


# ---------- portfolio replay -----------------------------------------------------------------
def replay(mkt: Market, trades: pd.DataFrame, p: dict, sides) -> pd.Series:
    """Daily value of a $100,000 sleeve; fixed dollar size, capped concurrent positions."""
    t = trades[(trades.skipped == "") & trades.side.isin(sides)].sort_values("entry_date")
    size = p["capital"] / p["max_positions"]
    side_cost = (p["commission_bps"] + p["slippage_bps"]) / 1e4
    daily_borrow = p["borrow_bps_per_year"] / 1e4 / 252
    pnl = pd.Series(0.0, index=mkt.sessions)
    open_until = []
    for r in t.itertuples():
        open_until = [d for d in open_until if d > r.entry_date]
        if len(open_until) >= p["max_positions"]:
            continue
        open_until.append(r.exit_date)
        i, j = mkt.sessions.get_loc(r.entry_date), mkt.sessions.get_loc(r.exit_date)
        path = (1 + mkt.returns[r.symbol].iloc[i + 1:j + 1].fillna(0)).cumprod()
        mark = r.side * size * (path - 1)
        daily = mark.diff().fillna(mark.iloc[0])
        if r.side == -1:
            daily -= size * daily_borrow
        pnl.loc[daily.index] += daily.values
        pnl.iloc[i] -= size * side_cost
        pnl.iloc[j] -= size * side_cost
    return p["capital"] + pnl.cumsum()


def perf(values: pd.Series) -> dict:
    r = values.pct_change().dropna()
    dd = (values / values.cummax() - 1).min()
    sd, dn = r.std(), r[r < 0].std()
    return dict(net_return=float(values.iloc[-1] / values.iloc[0] - 1),
                sharpe=float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
                sortino=float(r.mean() / dn * np.sqrt(252)) if dn > 0 else 0.0,
                max_drawdown=float(dd))


def boot_ci(x, rng, B=2000):
    x = np.asarray(x)
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ---------- the study --------------------------------------------------------------------------
def run(mkt: Market, prereg_path: Path) -> dict:
    raw = prereg_path.read_bytes()
    p = json.loads(raw)
    out = {"prereg_sha256": hashlib.sha256(raw).hexdigest()}   # locked before any result exists
    rng = np.random.default_rng(p["seed"])

    ev = dedupe(mkt.events)
    out["events_raw"], out["events_dedup"] = len(mkt.events), len(ev)
    trades = equity_trades(mkt, ev, p)
    ok = trades[trades.skipped == ""].copy()
    cutoff = ok.entry_date.quantile(1 - p["holdout_fraction"])
    ok["sample"] = np.where(ok.entry_date > cutoff, "holdout", "discovery")
    out["holdout_starts"] = str(pd.Timestamp(cutoff).date())

    res = {}
    for kind, side in (("long_raises", 1), ("short_cuts", -1)):
        for sample in ("discovery", "holdout"):
            s = ok[(ok.side == side) & (ok["sample"] == sample)]
            if len(s) == 0:
                continue
            by_month = s.groupby(s.entry_date.dt.to_period("M")).net_excess.sum()
            drop_best = s[s.entry_date.dt.to_period("M") != by_month.idxmax()].net_excess.mean()
            drop_top5 = s.drop(s.net_excess.nlargest(5).index).net_excess.mean()
            res[f"{kind}_{sample}"] = dict(n=int(len(s)), mean_net_excess=float(s.net_excess.mean()),
                                           ci95=boot_ci(s.net_excess, rng),
                                           mean_without_best_month=float(drop_best),
                                           mean_without_top5_trades=float(drop_top5),
                                           thin_sample=bool(len(s) < p["min_events_per_side"]))
    for sample in ("discovery", "holdout"):
        s = ok[ok["sample"] == sample]
        by_month = s.groupby(s.entry_date.dt.to_period("M")).net_excess.sum()
        res[f"combined_{sample}"] = dict(
            n=int(len(s)), mean_net_excess=float(s.net_excess.mean()), ci95=boot_ci(s.net_excess, rng),
            mean_without_best_month=float(s[s.entry_date.dt.to_period("M") != by_month.idxmax()].net_excess.mean()),
            mean_without_top5_trades=float(s.drop(s.net_excess.nlargest(5).index).net_excess.mean()),
            thin_sample=bool(len(s) < 2 * p["min_events_per_side"]))
    out["equity"] = res

    hold = ok[ok["sample"] == "holdout"].assign(skipped="")
    rnd = matched_random(mkt, hold, ev, p, rng)
    obs = float(hold.net_excess.mean())
    out["random_baseline"] = dict(observed=obs, random_mean=float(rnd.mean()),
                                  percentile=float((rnd < obs).mean() * 100))

    sleeves = {name: replay(mkt, ok, p, sides) for name, sides in
               (("long", [1]), ("short", [-1]), ("combined", [1, -1]))}
    spy_curve = p["capital"] * (1 + mkt.spy).cumprod()
    out["portfolios"] = {k: perf(v) for k, v in sleeves.items()} | {"spy_buy_hold": perf(spy_curve)}

    opt = option_trades(mkt, ok, p)
    filled = opt[opt.skipped == ""]
    out["options"] = dict(candidates=int(len(opt)), filled=int(len(filled)),
                          skipped=opt[opt.skipped != ""].skipped.value_counts().to_dict(),
                          mean_return=float(filled.ret.mean()) if len(filled) else None,
                          shares_mean_return_same_events=float(
                              ok.set_index(["symbol", "entry_date"]).loc[
                                  list(zip(filled.symbol, filled.entry_date))].net.mean()) if len(filled) else None)

    h = res.get("combined_holdout", {})   # primary endpoint: signed raises + cuts, holdout only
    reasons = []
    if not h or h["thin_sample"]:
        reasons.append("fewer holdout events than the pre-registered minimum")
    elif h["ci95"][0] <= 0:
        reasons.append("holdout 95% interval for mean net excess return includes zero")
    if h and h.get("mean_without_best_month", 0) <= 0:
        reasons.append("result disappears without the best month")
    if out["random_baseline"]["percentile"] < p["random_percentile_required"]:
        reasons.append("does not beat matched random selections at the pre-registered percentile")
    out["verdict"] = "REJECT" if reasons else "KEEP FOR PAPER TRADING"
    out["reasons"] = reasons
    out["_frames"] = dict(trades=trades, options=opt, sleeves=sleeves)
    return out
