import json
from pathlib import Path

import pandas as pd
import pytest

from eventpilot.data import load_market
from eventpilot.study import dedupe, entry_close_index, equity_trades, option_trades, run

PRE = Path(__file__).resolve().parents[1] / "prereg.json"
P = json.loads(PRE.read_text())


@pytest.fixture(scope="module")
def null():
    return run(load_market(drift_bps=0), PRE)


def test_entry_is_after_first_seen():
    m = load_market()
    for e in dedupe(m.events).itertuples():
        i = entry_close_index(e.first_seen, m.sessions)
        if i < len(m.sessions):
            assert m.sessions[i] + pd.Timedelta(hours=16) > e.first_seen


def test_after_close_headline_waits_a_session():
    s = pd.bdate_range("2024-01-02", periods=5)
    assert entry_close_index(s[1] + pd.Timedelta(hours=12), s) == 1
    assert entry_close_index(s[1] + pd.Timedelta(hours=17), s) == 2


def test_revisions_are_dropped():
    m = load_market()
    ev = dedupe(m.events)
    assert len(ev) < len(m.events)
    assert not ev.duplicated(["symbol", "headline_id"]).any()


def test_deterministic(null):
    again = run(load_market(drift_bps=0), PRE)
    assert again["equity"] == null["equity"]
    assert again["random_baseline"] == null["random_baseline"]


def test_no_edge_is_rejected(null):
    assert null["verdict"] == "REJECT"


def test_planted_edge_is_found():
    assert run(load_market(drift_bps=15), PRE)["verdict"] == "KEEP FOR PAPER TRADING"


def test_shorts_labelled_hypothetical():
    m = load_market()
    t = equity_trades(m, dedupe(m.events), P)
    t = t[t.skipped == ""]
    assert (t[t.side == -1].borrow_label != "").all()


def test_options_respect_premium_cap_and_log_skips():
    m = load_market()
    t = equity_trades(m, dedupe(m.events), P)
    o = option_trades(m, t, P)
    filled = o[o.skipped == ""]
    assert (filled.premium <= P["max_premium"]).all()
    assert (filled.qty >= 1).all() and (filled.qty == filled.qty.round()).all()
    assert (o.skipped != "").sum() > 0          # every skipped candidate is recorded with a reason
