"""
Analytics layer over the auction log. Covers the specific JD asks:
  - fill rate trends by supply/slot
  - bid spread and auction depth analysis
  - ad load effect on advertiser performance (CTR)
  - simulate auction structure changes (reserve price) and their revenue/fill impact
  - validate a simple financial model of projected revenue against realized revenue
"""
import numpy as np
import pandas as pd
from scipy import stats


def load():
    auctions = pd.read_parquet("data/auctions.parquet")
    return auctions


def fill_rate_by_slot(df):
    return df.groupby("slot_type")["filled"].mean().sort_values(ascending=False)


def fill_rate_trend(df):
    return df.groupby("day")["filled"].mean()


def auction_depth_vs_revenue(df):
    """Does deeper auctions (more bidders) correlate with higher price paid?
    Standard supply-side question: is thin auction depth costing revenue?"""
    filled = df[df["filled"]]
    corr, p = stats.pearsonr(filled["auction_depth"], filled["price_paid"])
    by_depth = filled.groupby("auction_depth")["price_paid"].mean()
    return {"pearson_r": round(corr, 4), "p_value": p, "avg_price_by_depth": by_depth}


def bid_spread_analysis(df):
    filled = df[df["filled"]]
    return {
        "mean_spread": round(filled["bid_spread"].mean(), 4),
        "median_spread": round(filled["bid_spread"].median(), 4),
        "spread_by_slot": filled.groupby("slot_type")["bid_spread"].mean().round(4),
        "pct_thin_auctions": round((filled["bid_spread"] < 0.10).mean(), 4),  # near-tied auctions
    }


def ad_load_effect_on_ctr(df):
    """Regress realized CTR on ad_load, controlling for relevance.
    This is the exact 'ad load effects on advertiser performance' question
    the JD calls out."""
    filled = df[df["filled"]].copy()
    X = filled[["ad_load", "winner_relevance"]].values
    X = np.column_stack([np.ones(len(X)), X])
    y = filled["realized_ctr"].values
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = len(y) - X.shape[1]
    mse = (resid ** 2).sum() / dof
    cov = mse * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_stat = coef / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_stat), dof))
    return {
        "intercept": coef[0], "ad_load_coef": coef[1], "relevance_coef": coef[2],
        "ad_load_p_value": p_vals[1],
        "interpretation": f"Each additional ad on page is associated with a "
                           f"{coef[1]*100:.3f} pp change in CTR, controlling for relevance "
                           f"(p={p_vals[1]:.2e})."
    }


def simulate_reserve_price_change(df, slot, pct_change):
    """Simulate what happens to fill rate and revenue if reserve price for a
    slot type changes by pct_change (e.g. +0.10 = +10%). Recomputes fill
    using stored top ad-rank vs new reserve; this is a lower bound since it
    doesn't model bidder response, which is flagged in the README."""
    sub = df[df["slot_type"] == slot].copy()
    current_reserve = sub["reserve_price"].iloc[0]
    new_reserve = current_reserve * (1 + pct_change)

    # approximate top ad-rank as top_bid * winner_relevance where filled,
    # else infer a floor from top_bid alone (conservative estimate)
    top_ad_rank = np.where(sub["filled"], sub["top_bid"] * sub["winner_relevance"],
                            sub["top_bid"] * 0.5)

    would_fill_now = top_ad_rank >= current_reserve
    would_fill_new = top_ad_rank >= new_reserve

    fill_rate_now = would_fill_now.mean()
    fill_rate_new = would_fill_new.mean()

    revenue_now = sub.loc[sub["filled"], "price_paid"].sum()
    # for newly-priced auctions still filled, price floor rises to new_reserve minimum
    still_filled = sub[would_fill_new]
    revenue_new = np.maximum(still_filled["price_paid"], new_reserve).sum()

    return {
        "slot": slot, "current_reserve": round(current_reserve, 3),
        "new_reserve": round(new_reserve, 3),
        "fill_rate_now": round(fill_rate_now, 4), "fill_rate_new": round(fill_rate_new, 4),
        "fill_rate_delta_pp": round((fill_rate_new - fill_rate_now) * 100, 2),
        "revenue_now": round(revenue_now, 2), "revenue_new": round(revenue_new, 2),
        "revenue_delta_pct": round((revenue_new - revenue_now) / revenue_now * 100, 2),
    }


def validate_revenue_model(df):
    """Financial model: forecast day N revenue per slot using day N-1's
    observed fill rate and average price (naive carry-forward model),
    then validate the forecast against day N's actual revenue. This is a
    genuine out-of-sample check, not a same-day tautology.
    Maps to the 'validate financial models through analysis' JD line."""
    daily = df.groupby(["slot_type", "day"]).agg(
        actual_revenue=("price_paid", "sum"),
        fill_rate=("filled", "mean"),
        avg_price=("price_paid", lambda s: s[s > 0].mean() if (s > 0).any() else 0),
        n_auctions=("filled", "size"),
    ).reset_index().sort_values(["slot_type", "day"])

    daily["proj_fill_rate"] = daily.groupby("slot_type")["fill_rate"].shift(1)
    daily["proj_avg_price"] = daily.groupby("slot_type")["avg_price"].shift(1)
    daily["projected_revenue"] = (daily["proj_fill_rate"] * daily["proj_avg_price"] * daily["n_auctions"])

    valid = daily.dropna(subset=["projected_revenue"]).copy()
    valid["abs_error_pct"] = (
        (valid["projected_revenue"] - valid["actual_revenue"]).abs() / valid["actual_revenue"] * 100
    )
    return valid, valid["abs_error_pct"].mean()


if __name__ == "__main__":
    df = load()
    print("=== Fill rate by slot ===")
    print(fill_rate_by_slot(df).round(4))

    print("\n=== Auction depth vs revenue ===")
    res = auction_depth_vs_revenue(df)
    print(f"Pearson r = {res['pearson_r']}, p = {res['p_value']:.2e}")

    print("\n=== Bid spread ===")
    bs = bid_spread_analysis(df)
    print(f"Mean spread: {bs['mean_spread']}, thin-auction rate: {bs['pct_thin_auctions']}")

    print("\n=== Ad load -> CTR ===")
    al = ad_load_effect_on_ctr(df)
    print(al["interpretation"])

    print("\n=== Reserve price simulation: search_top +15% ===")
    sim = simulate_reserve_price_change(df, "search_top", 0.15)
    print(sim)

    print("\n=== Revenue model validation ===")
    merged, mape = validate_revenue_model(df)
    print(f"Mean absolute % error (projected vs actual revenue): {mape:.2f}%")
