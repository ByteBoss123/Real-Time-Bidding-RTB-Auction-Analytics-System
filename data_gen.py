"""
Generates synthetic second-price (GSP) ad auction event logs.

Each row = one ad auction (one impression opportunity). Multiple advertisers
bid; winner is decided by ad rank (bid * relevance), price paid follows
generalized second-price rules. Includes ad load and CTR so downstream
analysis can quantify ad-load effects on advertiser performance, matching
the kind of bid-flow -> optimization -> delivery data an Ads Science team
would log.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

SLOT_TYPES = ["search_top", "search_side", "detail_page", "video_pre_roll"]
PUBLISHERS = [f"pub_{i}" for i in range(1, 13)]
N_ADVERTISERS = 400


def _advertiser_pool(n=N_ADVERTISERS):
    # Each advertiser has a latent budget aggressiveness and baseline relevance quality.
    budget_factor = RNG.lognormal(mean=0.0, sigma=0.6, size=n)
    quality = np.clip(RNG.normal(0.65, 0.15, size=n), 0.05, 0.99)
    return pd.DataFrame({
        "advertiser_id": [f"adv_{i:04d}" for i in range(n)],
        "budget_factor": budget_factor,
        "base_quality": quality,
    })


def generate_auctions(n_auctions=60000, seed=42):
    global RNG
    RNG = np.random.default_rng(seed)
    advertisers = _advertiser_pool()

    rows = []
    for i in range(n_auctions):
        slot = RNG.choice(SLOT_TYPES, p=[0.35, 0.25, 0.30, 0.10])
        publisher = RNG.choice(PUBLISHERS)
        hour = RNG.integers(0, 24)
        day = RNG.integers(0, 30)

        # ad load: how many ads already shown in this session/page (0-6)
        ad_load = RNG.poisson(2.1 if slot != "video_pre_roll" else 0.6)
        ad_load = int(np.clip(ad_load, 0, 6))

        # auction depth: number of eligible bidders, varies by slot popularity + time of day
        base_depth = {"search_top": 9, "search_side": 5, "detail_page": 6, "video_pre_roll": 3}[slot]
        tod_mult = 1.25 if 11 <= hour <= 22 else 0.7
        depth = max(1, RNG.poisson(base_depth * tod_mult))

        bidders = advertisers.sample(n=min(depth, len(advertisers)), random_state=int(RNG.integers(0, 1e9)))

        # relevance score: base quality + auction-specific noise (targeting match quality)
        relevance = np.clip(bidders["base_quality"].values + RNG.normal(0, 0.08, size=len(bidders)), 0.02, 1.0)

        # bid: advertiser budget factor * a base CPM curve by slot, with noise
        slot_cpm = {"search_top": 2.10, "search_side": 1.10, "detail_page": 1.45, "video_pre_roll": 3.20}[slot]
        raw_bid = bidders["budget_factor"].values * slot_cpm * RNG.lognormal(0, 0.35, size=len(bidders))
        bid = np.round(np.clip(raw_bid, 0.05, None), 4)

        ad_rank = bid * relevance
        reserve_price = {
            "search_top": 1.05, "search_side": 0.55,
            "detail_page": 0.85, "video_pre_roll": 1.90,
        }[slot]

        order = np.argsort(-ad_rank)
        ad_rank_sorted = ad_rank[order]
        bid_sorted = bid[order]
        rel_sorted = relevance[order]
        adv_sorted = bidders["advertiser_id"].values[order]

        filled = ad_rank_sorted[0] >= reserve_price if len(ad_rank_sorted) else False

        if filled:
            winner = adv_sorted[0]
            winner_bid = bid_sorted[0]
            winner_rel = rel_sorted[0]
            if len(ad_rank_sorted) > 1:
                # GSP: price such that winner's ad_rank just beats runner-up's ad_rank
                price = max(reserve_price, ad_rank_sorted[1] / winner_rel)
            else:
                price = reserve_price
            price = round(min(price, winner_bid), 4)
            top_bid = float(bid_sorted[0])
            second_bid = float(bid_sorted[1]) if len(bid_sorted) > 1 else float(bid_sorted[0])
            bid_spread = round(top_bid - second_bid, 4)
        else:
            winner, winner_bid, winner_rel, price = None, None, None, 0.0
            top_bid = float(bid_sorted[0]) if len(bid_sorted) else 0.0
            second_bid = float(bid_sorted[1]) if len(bid_sorted) > 1 else top_bid
            bid_spread = round(top_bid - second_bid, 4)

        # CTR realized: driven by relevance and negatively by ad_load (more clutter -> lower CTR)
        if filled:
            base_ctr = 0.02 + 0.05 * winner_rel
            ctr = max(0.0005, base_ctr * (1 - 0.09 * ad_load) + RNG.normal(0, 0.004))
            clicked = RNG.random() < ctr
        else:
            ctr, clicked = 0.0, False

        rows.append({
            "auction_id": i,
            "day": day,
            "hour": hour,
            "slot_type": slot,
            "publisher_id": publisher,
            "ad_load": ad_load,
            "auction_depth": len(bidders),
            "reserve_price": reserve_price,
            "top_bid": top_bid,
            "second_bid": second_bid,
            "bid_spread": bid_spread,
            "filled": filled,
            "winner_advertiser": winner,
            "winner_relevance": winner_rel,
            "price_paid": price,
            "realized_ctr": ctr,
            "clicked": clicked,
        })

    df = pd.DataFrame(rows)
    return df, advertisers


if __name__ == "__main__":
    df, adv = generate_auctions()
    df.to_parquet("data/auctions.parquet", index=False)
    adv.to_parquet("data/advertisers.parquet", index=False)
    print(f"Generated {len(df):,} auctions | fill rate = {df['filled'].mean():.3f}")
    print(df.head(3).to_string())
