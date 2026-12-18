> **Proprietary - All Rights Reserved.** Licensed to Sandeep Grover. No reuse, copying, modification, or distribution without prior written permission. See LICENSE.

# Event Alpha Pilot

A pre-registered event study for one trading hypothesis: **do explicit company guidance raises (long) and cuts (short) predict 20-session returns in excess of SPY, after costs?** It compares shares with purchased calls and puts on the same events.

It runs end to end on a seeded synthetic market, so every number reproduces. Replace `eventpilot/data.load_market()` with loaders for real daily bars, timestamped headlines and option snapshots.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                  # no planted edge: the study should REJECT
python main.py --drift-bps 15   # planted 15 bps/day post-event drift: the study should find it
pytest -q
```

Outputs go to `output/`: `results.json`, `trades.csv` (equity ledger incl. skipped events and reasons), `options.csv` (contract ledger incl. skipped quotes), `daily_values.csv` (long, short and combined $100,000 sleeves).

## Design decisions (fixed in `prereg.json` before any result is computed)

| Rule | Implementation | Why |
|---|---|---|
| Pre-registration | `prereg.json` is hashed (SHA-256) into `results.json` before performance is measured | hypotheses and rejection rules cannot drift after seeing results |
| Event timing | first time a headline was seen; later revisions of the same headline dropped | revisions leak information that was not available at the time |
| Entry | close of the first session that ends after the headline timestamp; after-close news waits a session | prevents look-ahead |
| Survivorship | delisted names stay in the universe with their delisting loss | dropping dead stocks flatters results |
| Costs | commission + slippage per side; short borrow fee, labelled hypothetical where no borrow history exists | most small edges disappear after costs |
| Holdout | last 30% of events, chronological; the verdict uses the holdout only | discovery-sample results are optimistic |
| Baselines | SPY buy and hold, plus random stocks matched by date, sector and liquidity (300 draws) | separates market exposure from stock selection |
| Concentration | mean without the best month and without the top 5 trades | one lucky month is not an edge |
| Options rule | nearest-to-money call (raise) or put (cut), 38 days to expiry, entry at ask, exit at bid, whole contracts, $1,000 premium cap, commissions | realistic fills; stale or missing quotes are skipped and logged |
| Uncertainty | bootstrap 95% interval for mean net excess return | a point estimate hides the range |

## Rejection rules

The idea is rejected if, in the holdout: the 95% interval includes zero, the sample is below the pre-registered minimum, the result disappears without the best month, or it does not beat matched random selections at the 95th percentile. A rejection is a valid result.

## Pipeline

```mermaid
flowchart LR
  A[Headlines + bars + option quotes] --> B[Deduplicate, first-seen time]
  B --> C[Entry at first eligible close]
  C --> D[Equity trades: long raises, short cuts]
  C --> E[Option trades: ask in, bid out]
  D --> F[Holdout tests + matched random baseline]
  D --> G[100k sleeves vs SPY]
  E --> H[results.json + ledgers]
  F --> H
  G --> H
  H --> I[Verdict]
```

## Known simplifications

- Synthetic option prices come from Black-Scholes with a constant implied volatility per stock; real snapshots replace this.
- Dividends are not modelled in the synthetic data; with real data they are added to long returns and charged to shorts.
- Short sleeves use a fixed borrow fee; real borrow availability and rates replace it where history exists.
