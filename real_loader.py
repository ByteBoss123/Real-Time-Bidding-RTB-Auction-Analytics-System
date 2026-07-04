"""
Loads the real iPinYou campaign-1458 RTB sample (train.txt / test.txt),
sourced from wnzhang/rtbcontrol (companion code to "Feedback Control of
Real-Time Display Advertising", WSDM 2016), which sampled it from the
original iPinYou Global RTB Bidding Algorithm Competition dataset (2013).

Columns (tab-separated, no header):
  click        0/1, whether the ad was clicked
  market_price int, the real auction clearing price for this impression
               (RMB fen) -- i.e. what iPinYou's DSP paid to win. In a
               second-price auction, this is the minimum bid that would
               have won: any bid >= market_price wins, any bid below loses.
  pCTR         float, iPinYou's own predicted CTR at bid time
  exchange_id  int (1-3), which real ad exchange served the impression
"""
import pandas as pd

COLS = ["click", "market_price", "pCTR", "exchange_id"]


def load(split="train"):
    path = f"real_data/{split}.txt"
    df = pd.read_csv(path, sep="\t", header=None, names=COLS)
    df["click"] = df["click"].astype(int)
    df["market_price"] = df["market_price"].astype(float)
    df["exchange_id"] = df["exchange_id"].astype(int)
    return df


if __name__ == "__main__":
    train = load("train")
    test = load("test")
    print(f"train: {len(train):,} rows | test: {len(test):,} rows")
    print(f"overall click rate: {train['click'].mean():.5f}")
    print(f"market price: min={train['market_price'].min()}, "
          f"median={train['market_price'].median()}, max={train['market_price'].max()}")
    print("\nby exchange:")
    print(train.groupby("exchange_id").agg(
        n=("click", "size"), click_rate=("click", "mean"),
        avg_price=("market_price", "mean"), avg_pctr=("pCTR", "mean")
    ).round(5))
