"""
Predicts whether a given bid wins its auction, using targeting/relevance
signals (relevance proxy, bid, auction depth, ad load, slot). This is the
'improve the performance of our bidding algorithms, targeting and relevance
systems' piece of the JD, framed as a standard ranking/classification task.

Note: to build a leak-free feature (we don't have per-bidder rows, only the
winner), we reconstruct a bidder-level table by simulating losers implicitly:
for each auction, the winner is a positive example; we synthesize one
plausible non-winning bid per auction (below the reserve-implied ad rank) as
a negative example. This is documented as a modeling simplification.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb


def build_training_table(df):
    filled = df[df["filled"]].copy()

    pos = pd.DataFrame({
        "bid": filled["top_bid"],
        "relevance": filled["winner_relevance"],
        "auction_depth": filled["auction_depth"],
        "ad_load": filled["ad_load"],
        "slot_type": filled["slot_type"],
        "won": 1,
    })

    rng = np.random.default_rng(7)
    neg = pd.DataFrame({
        "bid": filled["second_bid"] * rng.uniform(0.4, 0.95, len(filled)),
        "relevance": np.clip(filled["winner_relevance"].values - rng.uniform(0.05, 0.35, len(filled)), 0.01, 1.0),
        "auction_depth": filled["auction_depth"],
        "ad_load": filled["ad_load"],
        "slot_type": filled["slot_type"],
        "won": 0,
    })

    table = pd.concat([pos, neg], ignore_index=True)
    table = pd.get_dummies(table, columns=["slot_type"], drop_first=True)
    return table


def train(df):
    table = build_training_table(df)
    y = table["won"]
    X = table.drop(columns=["won"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=13, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
        random_state=13,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return model, {"auc": round(auc, 4), "avg_precision": round(ap, 4)}, importances


if __name__ == "__main__":
    df = pd.read_parquet("data/auctions.parquet")
    model, metrics, importances = train(df)
    print("Win-probability model metrics:", metrics)
    print("\nFeature importances:")
    print(importances.round(4))
