import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
from data_gen import generate_auctions
from analytics import (
    fill_rate_by_slot, auction_depth_vs_revenue, bid_spread_analysis,
    ad_load_effect_on_ctr, simulate_reserve_price_change, validate_revenue_model
)
from win_model import build_training_table, train


@pytest.fixture(scope="module")
def df():
    d, _ = generate_auctions(n_auctions=8000, seed=1)
    return d


def test_gsp_price_never_exceeds_winning_bid(df):
    filled = df[df["filled"]]
    assert (filled["price_paid"] <= filled["top_bid"] + 1e-9).all()


def test_gsp_price_at_least_reserve(df):
    filled = df[df["filled"]]
    assert (filled["price_paid"] >= filled["reserve_price"] - 1e-9).all()


def test_fill_rate_between_zero_and_one(df):
    rates = fill_rate_by_slot(df)
    assert ((rates >= 0) & (rates <= 1)).all()


def test_video_slot_has_lowest_fill_rate(df):
    # Highest reserve price by design -> should show the tightest fill rate
    rates = fill_rate_by_slot(df)
    assert rates.idxmin() == "video_pre_roll"


def test_auction_depth_positively_correlated_with_revenue(df):
    res = auction_depth_vs_revenue(df)
    assert res["pearson_r"] > 0.1
    assert res["p_value"] < 0.01


def test_bid_spread_nonnegative_stats(df):
    res = bid_spread_analysis(df)
    assert res["mean_spread"] >= 0
    assert 0 <= res["pct_thin_auctions"] <= 1


def test_ad_load_reduces_ctr(df):
    res = ad_load_effect_on_ctr(df)
    assert res["ad_load_coef"] < 0
    assert res["ad_load_p_value"] < 0.05


def test_reserve_price_increase_lowers_or_holds_fill_rate(df):
    sim = simulate_reserve_price_change(df, "search_top", 0.20)
    assert sim["fill_rate_new"] <= sim["fill_rate_now"]


def test_reserve_price_decrease_raises_or_holds_fill_rate(df):
    sim = simulate_reserve_price_change(df, "detail_page", -0.20)
    assert sim["fill_rate_new"] >= sim["fill_rate_now"]


def test_revenue_forecast_reasonably_accurate(df):
    _, mape = validate_revenue_model(df)
    assert mape < 25  # naive carry-forward model should stay well under 25% MAPE


def test_training_table_balanced(df):
    table = build_training_table(df)
    counts = table["won"].value_counts()
    assert counts[0] == counts[1]


def test_win_model_beats_random(df):
    _, metrics, _ = train(df)
    assert metrics["auc"] > 0.75


def test_no_nulls_in_core_auction_fields(df):
    core = ["auction_id", "slot_type", "auction_depth", "ad_load", "filled", "bid_spread"]
    assert df[core].isnull().sum().sum() == 0
