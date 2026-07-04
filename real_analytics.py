"""
Analytics on the real iPinYou auction data. Every function here operates on
real click/market_price/pCTR/exchange_id records -- no synthetic rows.

Core technique: bid landscape / win-rate curve estimation. In a real
second-price RTB auction, you never observe competitors' individual bids,
only the market_price you had to clear. But that IS auction-depth
information in disguise: P(win | bid=b) = P(market_price <= b), estimated
directly from the empirical distribution of realized market prices. This is
the standard technique real DSPs use (see Zhang, Yuan & Wang, KDD 2014,
"Optimal Real-Time Bidding for Display Advertising" -- the same iPinYou
dataset), not something invented for this project.
"""
import numpy as np
import pandas as pd
from scipy import stats
from real_loader import load


def bid_landscape(df, max_bid=300):
    """Empirical win-rate curve: for each candidate bid b, what fraction of
    real auctions would that bid have won? This is the real, data-grounded
    analogue of 'auction depth' -- a thin/competitive market shows up as a
    win-rate curve that only reaches high win-rates at high bids."""
    prices = np.sort(df["market_price"].values)
    bids = np.arange(0, max_bid + 1)
    win_rate = np.searchsorted(prices, bids, side="right") / len(prices)
    return pd.DataFrame({"bid": bids, "win_rate": win_rate})


def exchange_kpis(df):
    """Real per-exchange KPIs: win volume, avg clearing price, realized CTR,
    and pCTR calibration. Maps to the JD's 'supply, optimization, ad load,
    and advertising mix effects' line -- exchange_id is the real supply
    dimension available in this dataset."""
    g = df.groupby("exchange_id").agg(
        impressions=("click", "size"),
        clicks=("click", "sum"),
        ctr=("click", "mean"),
        avg_price=("market_price", "mean"),
        avg_pctr=("pCTR", "mean"),
    )
    g["ecpc"] = g["avg_price"] * g["impressions"] / g["clicks"].replace(0, np.nan)
    return g.round(5)


def pctr_calibration(df, n_bins=10):
    """Is iPinYou's own predicted CTR well-calibrated against realized
    clicks? Bins impressions by pCTR decile and compares mean predicted vs
    mean realized CTR per bin -- exactly the kind of model-validation
    analysis the JD's 'validate financial models through analysis' line
    calls for, but against a real target-vs-realized outcome instead of a
    synthetic one."""
    d = df.copy()
    d["bin"] = pd.qcut(d["pCTR"], n_bins, duplicates="drop")
    cal = d.groupby("bin", observed=True).agg(
        n=("click", "size"), mean_pctr=("pCTR", "mean"), realized_ctr=("click", "mean")
    )
    cal["calibration_error"] = (cal["mean_pctr"] - cal["realized_ctr"]).abs()
    return cal


def ortb_optimal_bid(pctr, avg_ctr, c=60.0, lam=5.2e-7):
    """Optimal Real-Time Bidding formula (ORTB1) from Zhang, Yuan & Wang,
    KDD 2014 -- the actual published bidding strategy benchmarked on this
    exact iPinYou dataset. bid = sqrt(c/lambda * pCTR + c^2) - c
    c: base bid-shading constant, lambda: budget/Lagrange multiplier
    tuned to the campaign's spend pattern (not fit here beyond a
    reasonable starting point; a production system tunes lambda to hit a
    target spend rate)."""
    return np.sqrt((c / lam) * pctr + c ** 2) - c


def simulate_bidding_strategy(df, strategy_fn, budget, **kwargs):
    """Given a bidding strategy function (maps pCTR -> bid), simulate
    walking through real auctions in order, spending against a real budget,
    and using the REAL market_price to decide win/loss -- i.e. bid >=
    market_price wins at cost = market_price, exactly matching the real
    second-price mechanics that actually generated this data."""
    d = df.copy()
    d["bid"] = strategy_fn(d["pCTR"].values, **kwargs)
    d["would_win"] = d["bid"] >= d["market_price"]

    spend = 0.0
    clicks = 0
    wins = 0
    for _, row in d.iterrows():
        if not row["would_win"]:
            continue
        cost = row["market_price"]
        if spend + cost > budget:
            break
        spend += cost
        wins += 1
        clicks += row["click"]

    return {
        "wins": wins, "clicks": int(clicks), "spend": round(spend, 2),
        "ecpc": round(spend / clicks, 2) if clicks else None,
        "win_rate_of_eligible": round(wins / len(d), 4),
    }


def constant_bid_strategy(pctr, bid_value=70.0):
    return np.full_like(pctr, bid_value)


if __name__ == "__main__":
    train = load("train")

    print("=== Bid landscape (win rate at selected bids) ===")
    landscape = bid_landscape(train)
    for b in [20, 40, 60, 80, 100, 150]:
        wr = landscape.loc[landscape["bid"] == b, "win_rate"].values[0]
        print(f"  bid={b:>4} -> win_rate={wr:.3f}")

    print("\n=== Real exchange KPIs ===")
    print(exchange_kpis(train))

    print("\n=== pCTR calibration (real predicted vs realized) ===")
    cal = pctr_calibration(train)
    print(cal.round(6))
    print(f"Mean calibration error across bins: {cal['calibration_error'].mean():.6f}")

    print("\n=== Strategy comparison on real auctions, budget=200,000 fen ===")
    avg_ctr = train["click"].mean()
    ortb_result = simulate_bidding_strategy(train, ortb_optimal_bid, budget=200000, avg_ctr=avg_ctr)
    const_result = simulate_bidding_strategy(train, constant_bid_strategy, budget=200000)
    print("ORTB (published optimal strategy):", ortb_result)
    print("Constant bid (baseline):          ", const_result)
