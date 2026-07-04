import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from real_loader import load
from real_analytics import (
    bid_landscape, exchange_kpis, pctr_calibration,
    ortb_optimal_bid, simulate_bidding_strategy, constant_bid_strategy
)


@pytest.fixture(scope="module")
def train():
    return load("train")


def test_real_data_loaded_correctly(train):
    assert len(train) == 100_000
    assert set(train["click"].unique()) <= {0, 1}
    assert train["market_price"].min() >= 0


def test_real_click_rate_matches_published_stats(train):
    # iPinYou campaign 1458 published CTR is well under 0.1%
    ctr = train["click"].mean()
    assert 0.0003 < ctr < 0.002


def test_bid_landscape_is_monotonic(train):
    landscape = bid_landscape(train)
    assert (landscape["win_rate"].diff().dropna() >= 0).all()


def test_bid_landscape_bounds(train):
    landscape = bid_landscape(train)
    assert landscape["win_rate"].iloc[0] >= 0
    assert landscape["win_rate"].iloc[-1] <= 1.0001


def test_higher_bid_never_wins_less(train):
    landscape = bid_landscape(train)
    wr_low = landscape.loc[landscape["bid"] == 30, "win_rate"].values[0]
    wr_high = landscape.loc[landscape["bid"] == 150, "win_rate"].values[0]
    assert wr_high >= wr_low


def test_exchange_kpis_cover_all_real_exchanges(train):
    kpis = exchange_kpis(train)
    assert set(kpis.index) == {1, 2, 3}
    assert (kpis["impressions"] > 0).all()


def test_exchange_impression_counts_match_raw_data(train):
    kpis = exchange_kpis(train)
    assert kpis["impressions"].sum() == len(train)


def test_pctr_calibration_runs_and_bounds_error(train):
    cal = pctr_calibration(train)
    assert len(cal) > 0
    assert (cal["calibration_error"] >= 0).all()
    assert (cal["mean_pctr"] >= 0).all()


def test_ortb_bid_is_nonnegative(train):
    bids = ortb_optimal_bid(train["pCTR"].values, avg_ctr=train["click"].mean())
    assert (bids >= 0).all()


def test_ortb_bid_increases_with_pctr():
    ctr = 0.0008
    low = ortb_optimal_bid(np.array([0.0001]), ctr)[0]
    high = ortb_optimal_bid(np.array([0.005]), ctr)[0]
    assert high > low


def test_simulation_respects_budget(train):
    result = simulate_bidding_strategy(train.head(5000), constant_bid_strategy, budget=50000)
    assert result["spend"] <= 50000


def test_simulation_uses_real_market_price_for_win_decision(train):
    # A bid of 0 should almost never win against real market prices > 0
    result = simulate_bidding_strategy(
        train.head(5000), lambda p: np.zeros_like(p), budget=1_000_000
    )
    assert result["wins"] < 50  # only wins where real market_price == 0
