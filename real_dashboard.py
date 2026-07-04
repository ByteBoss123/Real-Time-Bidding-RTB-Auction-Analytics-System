"""
Real-data supply/bidding intelligence dashboard.
Run with: streamlit run real_dashboard.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from real_loader import load
from real_analytics import bid_landscape, exchange_kpis, pctr_calibration, ortb_optimal_bid

st.set_page_config(page_title="AdPulse - Real RTB Analytics", layout="wide")
st.title("AdPulse: Real RTB Auction Analytics")
st.caption("iPinYou campaign 1458, 2013 Global RTB Bidding Algorithm Competition. "
           "100,000 real impression records: click, market_price, pCTR, exchange_id.")

train = load("train")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Real Impressions", f"{len(train):,}")
col2.metric("Real Click Rate", f"{train['click'].mean()*100:.3f}%")
col3.metric("Avg Clearing Price", f"{train['market_price'].mean():.1f} fen")
col4.metric("Real Exchanges", train["exchange_id"].nunique())

st.subheader("Bid Landscape (Real Empirical Win-Rate Curve)")
st.caption("For each candidate bid, the fraction of real auctions it would have won, "
           "derived from the empirical distribution of real market clearing prices.")
landscape = bid_landscape(train)
st.plotly_chart(px.line(landscape, x="bid", y="win_rate"), use_container_width=True)

st.subheader("Real Exchange-Level KPIs")
kpis = exchange_kpis(train).reset_index()
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(px.bar(kpis, x="exchange_id", y="avg_price", title="Avg Clearing Price by Exchange"),
                     use_container_width=True)
with c2:
    st.plotly_chart(px.bar(kpis, x="exchange_id", y="ctr", title="Realized CTR by Exchange"),
                     use_container_width=True)
st.dataframe(kpis)

st.subheader("pCTR Calibration (Real Predicted vs. Realized CTR)")
st.caption("Is iPinYou's own predicted CTR well-calibrated against what actually happened?")
cal = pctr_calibration(train).reset_index()
cal["bin_label"] = cal["bin"].astype(str)
fig = px.bar(cal, x="bin_label", y=["mean_pctr", "realized_ctr"], barmode="group")
st.plotly_chart(fig, use_container_width=True)
st.write(f"Mean calibration error across bins: {cal['calibration_error'].mean():.6f}")

st.subheader("ORTB Optimal Bid Curve (Zhang, Yuan & Wang, KDD 2014)")
pctr_range = np.linspace(0, train["pCTR"].quantile(0.99), 200)
bids = ortb_optimal_bid(pctr_range, avg_ctr=train["click"].mean())
st.plotly_chart(px.line(x=pctr_range, y=bids, labels={"x": "pCTR", "y": "Optimal Bid"}),
                 use_container_width=True)
