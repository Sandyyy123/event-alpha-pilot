"""Run the pre-registered study and write results.json, trades.csv, options.csv, daily_values.csv."""
import argparse
import json
from pathlib import Path

import pandas as pd

from eventpilot.data import load_market
from eventpilot.study import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift-bps", type=float, default=0.0, help="planted post-event drift (0 = no edge)")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    res = run(load_market(drift_bps=a.drift_bps), Path("prereg.json"))
    fr = res.pop("_frames")
    fr["trades"].to_csv(out / "trades.csv", index=False)
    fr["options"].to_csv(out / "options.csv", index=False)
    pd.DataFrame(fr["sleeves"]).to_csv(out / "daily_values.csv")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("verdict", "reasons", "random_baseline", "portfolios")}, indent=2))


if __name__ == "__main__":
    main()
