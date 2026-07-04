"""
Revenue and supply intelligence dashboard. Streamlit, run with:
    streamlit run dashboard.py
"""
import pandas as pd
import streamlit as st
import plotly.express as px
from analytics import (
    load, fill_rate_by_slot, fill_rate_trend, auction_depth_vs_revenue,
    bid_spread_analysis, ad_load_effect_on_ctr, simulate_reserve_price_change,
    validate_revenue_model,
)

st.set_page_config(page_title="AdPulse - Ads Supply Intelligence", layout="wide")
st.title("AdPulse: Ad Auction & Supply Intelligence")
st.caption("Synthetic bid-flow -> optimization -> delivery analytics, modeled on GSP ad auction mechanics.")

df = load()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Auctions", f"{len(df):,}")
col2.metric("Overall Fill Rate", f"{df['filled'].mean()*100:.1f}%")
col3.metric("Total Revenue", f"${df['price_paid'].sum():,.0f}")
col4.metric("Avg Auction Depth", f"{df['auction_depth'].mean():.1f}")

st.subheader("Fill Rate by Slot Type")
rates = fill_rate_by_slot(df).reset_index()
rates.columns = ["slot_type", "fill_rate"]
st.plotly_chart(px.bar(rates, x="slot_type", y="fill_rate"), use_container_width=True)

st.subheader("Fill Rate Trend (Daily)")
trend = fill_rate_trend(df).reset_index()
trend.columns = ["day", "fill_rate"]
st.plotly_chart(px.line(trend, x="day", y="fill_rate"), use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Auction Depth vs Revenue")
    res = auction_depth_vs_revenue(df)
    st.write(f"Pearson r = {res['pearson_r']}, p = {res['p_value']:.2e}")
    depth_df = res["avg_price_by_depth"].reset_index()
    depth_df.columns = ["auction_depth", "avg_price_paid"]
    st.plotly_chart(px.scatter(depth_df, x="auction_depth", y="avg_price_paid", trendline="ols"),
                     use_container_width=True)

with c2:
    st.subheader("Bid Spread by Slot")
    bs = bid_spread_analysis(df)
    spread_df = bs["spread_by_slot"].reset_index()
    spread_df.columns = ["slot_type", "avg_bid_spread"]
    st.plotly_chart(px.bar(spread_df, x="slot_type", y="avg_bid_spread"), use_container_width=True)
    st.write(f"Thin-auction rate (spread < $0.10): {bs['pct_thin_auctions']*100:.1f}%")

st.subheader("Ad Load Effect on CTR")
al = ad_load_effect_on_ctr(df)
st.write(al["interpretation"])

st.subheader("Reserve Price Simulation")
slot = st.selectbox("Slot type", df["slot_type"].unique())
pct = st.slider("Reserve price change (%)", -50, 50, 15) / 100
sim = simulate_reserve_price_change(df, slot, pct)
sc1, sc2, sc3 = st.columns(3)
sc1.metric("Fill Rate Δ", f"{sim['fill_rate_delta_pp']:+.2f} pp")
sc2.metric("Revenue Δ", f"{sim['revenue_delta_pct']:+.2f}%")
sc3.metric("New Reserve", f"${sim['new_reserve']:.2f}")

st.subheader("Revenue Model Validation (Naive Forecast vs Actual)")
merged, mape = validate_revenue_model(df)
st.write(f"Mean absolute % error: {mape:.2f}%")
st.dataframe(merged.tail(20))
