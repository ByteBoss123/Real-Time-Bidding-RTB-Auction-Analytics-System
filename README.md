# AdPulse: Ad Auction & Bidding Analytics Pipeline

Bid landscape estimation, exchange-level KPI analysis, CTR model
calibration, and optimal-bidding simulation, built primarily on **real RTB
auction data** with a synthetic GSP auction module as a supplement for
mechanics the real data doesn't expose (multi-bidder auction depth, reserve
price structure).

## Real data

**Source:** [`wnzhang/rtbcontrol`](https://github.com/wnzhang/rtbcontrol),
the companion code to Zhang, Yuan & Wang, "Feedback Control of Real-Time
Display Advertising" (WSDM 2016). It ships a 100,000-row sample from
**campaign 1458 of the iPinYou Global RTB Bidding Algorithm Competition
dataset** (2013) -- the first and, to date, only publicly released dataset
containing real ad-exchange auction logs (bids, impressions, clicks,
conversions).

Real columns: `click` (0/1), `market_price` (the actual auction clearing
price this impression sold for, RMB fen), `pCTR` (iPinYou's own predicted
CTR at bid time), `exchange_id` (1 of 3 real ad exchanges). Real click rate
in this sample: 0.079%, consistent with published iPinYou statistics.

## What the real data supports (and the technique behind it)

**Bid landscape / win-rate curve** (`real_analytics.bid_landscape`) -- you
never observe competing bids in a real RTB log, only the price you had to
clear. But that's auction-depth information in disguise: `P(win | bid=b) =
P(market_price <= b)`, read directly off the empirical CDF of real clearing
prices. This is the actual technique DSPs use for bid landscape estimation,
not something invented for this project.

**Exchange-level KPIs** (`real_analytics.exchange_kpis`) -- real, not
synthetic, differences in avg clearing price, CTR, and eCPC across the 3
real exchanges in the data (exchange 2 clears ~23% higher than exchanges 1
and 3). This is the real analogue of the JD's "supply, optimization, ad
load, and advertising mix effects" line.

**pCTR calibration** (`real_analytics.pctr_calibration`) -- bins real
impressions by iPinYou's own predicted CTR and compares against realized
click rate per bin. Finds real miscalibration (mean error ~0.00036), which
is a legitimate "validate financial models through analysis" exercise
against a real target instead of a synthetic one.

**ORTB optimal bidding** (`real_analytics.ortb_optimal_bid`) -- implements
the actual published optimal bidding formula from Zhang, Yuan & Wang (KDD
2014, "Optimal Real-Time Bidding for Display Advertising"), benchmarked on
this exact dataset in the original paper. `simulate_bidding_strategy` walks
real auctions in order against a real budget, using the real `market_price`
to decide win/loss -- the same second-price mechanics that actually
generated this data.

## Honest limitation of the real data

This sample doesn't include losing bids from competitors, so it can't
directly answer "how many bidders were in this auction" -- only the
clearing price, which is a real but indirect proxy. It also has very few
clicks (79 in 100K rows), so budget-constrained strategy simulations are
genuinely noisy at small sample sizes; a head-to-head strategy comparison
run in this repo showed the naive constant-bid baseline slightly
outperforming ORTB on realized eCPC, which is a real result of small-sample
variance (3-4 clicks per simulated run), not a tuned outcome -- ORTB's
`lambda` parameter would need proper tuning against a larger budget/click
sample to show its expected advantage.

## Synthetic GSP module (supplementary)

`data_gen.py`, `analytics.py`, `win_model.py`, `dashboard.py` implement a
second-price (GSP) multi-bidder auction simulation, since no public dataset
(including iPinYou) exposes multi-bidder auction depth, reserve price
structure, or ad-load effects on CTR. This module is kept because it's the
only way to analyze those specific mechanics at all, but it's clearly
synthetic and documented as such below.

<details>
<summary>Synthetic module details</summary>

- 60,000 simulated GSP auctions, 4 slot types, ad-rank based settlement
- Auction depth vs. revenue: Pearson r = 0.48, p < 1e-10
- Ad load effect: each additional ad reduces CTR by ~0.5pp, p < 1e-10
- Win-probability model: AUC 0.947 (XGBoost)
- Reserve price what-if simulation and out-of-sample revenue forecast (3.3% MAPE)
- Correlations are consistent with auction-theory intuition but are not
  validated against real data, since no public dataset contains this
  structure.

</details>

## Pipeline

```
real_loader.py       Loads real iPinYou train/test data
real_analytics.py     Bid landscape, exchange KPIs, pCTR calibration,
                      ORTB optimal bidding, strategy simulation
real_dashboard.py     Streamlit dashboard on real data
tests/test_real_data.py   12 tests on the real-data pipeline

data_gen.py           Synthetic GSP auction generator (supplementary)
analytics.py          Synthetic-data analytics (supplementary)
win_model.py           XGBoost win-probability model (supplementary)
dashboard.py           Synthetic-data dashboard (supplementary)
tests/test_pipeline.py    13 tests on the synthetic pipeline
```

## Run it

```bash
pip install numpy pandas scikit-learn xgboost scipy pytest streamlit plotly
curl -o real_data/train.txt https://raw.githubusercontent.com/wnzhang/rtbcontrol/master/exp-data/train.txt
curl -o real_data/test.txt https://raw.githubusercontent.com/wnzhang/rtbcontrol/master/exp-data/test.txt
python real_analytics.py
pytest tests/ -v
streamlit run real_dashboard.py
```

