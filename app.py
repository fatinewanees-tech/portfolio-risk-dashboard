"""Portfolio Risk Dashboard: run with `streamlit run app.py`."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from risk import metrics as m
from risk.backtest import backtest_var
from risk.data import load_prices, load_sample_prices
from risk.stress import ASSET_CLASSES, guess_asset_class, run_stress

st.set_page_config(page_title="Portfolio Risk Dashboard", layout="wide")
st.title("Portfolio Risk Dashboard")
st.caption("Value at Risk, Expected Shortfall, stress tests and VaR backtesting for a custom portfolio.")

# ---------- Sidebar inputs ----------
with st.sidebar:
    st.header("Portfolio")
    source = st.radio("Data source", ["Live (Yahoo Finance)", "Offline sample"], index=0)
    if source.startswith("Live"):
        tickers_raw = st.text_input("Tickers (comma separated)", "AAPL, MSFT, JPM, XOM, TLT")
        years = st.slider("History (years)", 2, 15, 5)
    else:
        tickers_raw = "TECH, BANK, ENERGY, BONDS, GOLD"
        st.info("Synthetic prices bundled with the repo, including a simulated crisis window.")
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]

    st.subheader("Weights (%)")
    weights = []
    for t in tickers:
        weights.append(st.number_input(t, 0.0, 100.0, round(100 / len(tickers), 1), 1.0, key=f"w_{t}"))

    st.header("Risk settings")
    value = st.number_input("Portfolio value ($)", 1_000.0, 1e9, 100_000.0, 10_000.0)
    confidence = st.select_slider("Confidence", [0.90, 0.95, 0.975, 0.99], value=0.95)
    horizon = st.slider("Horizon (days)", 1, 20, 1)


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def get_live(tickers: tuple[str, ...], years: int) -> pd.DataFrame:
    start = (date.today() - timedelta(days=365 * years)).isoformat()
    return load_prices(list(tickers), start)


if not tickers or sum(weights) == 0:
    st.warning("Add at least one ticker with a non-zero weight.")
    st.stop()

try:
    prices = get_live(tuple(tickers), years) if source.startswith("Live") else load_sample_prices()
except Exception as exc:  # network or bad ticker
    st.error(f"Couldn't load live prices ({exc}). Showing the offline sample instead.")
    prices = load_sample_prices()
    tickers = list(prices.columns)
    weights = [100 / len(tickers)] * len(tickers)

w = m.normalize_weights(weights)
asset_rets = m.simple_returns(prices)
port = m.portfolio_returns(asset_rets, w)

# ---------- Headline metrics ----------
hist = m.historical_var(port, confidence, horizon)
para = m.parametric_var(port, confidence, horizon)
mc, sims = m.monte_carlo_var(asset_rets, w, confidence, horizon)
es = m.expected_shortfall(port, confidence) * np.sqrt(horizon)

pct = f"{confidence:.1%}".rstrip("0").rstrip(".")
st.subheader(f"{horizon}-day VaR at {pct} confidence")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Historical VaR", f"${hist * value:,.0f}", f"{hist:.2%} of value", delta_color="off")
c2.metric("Parametric VaR", f"${para * value:,.0f}", f"{para:.2%}", delta_color="off")
c3.metric("Monte Carlo VaR", f"${mc * value:,.0f}", f"{mc:.2%}", delta_color="off")
c4.metric("Expected Shortfall", f"${es * value:,.0f}", f"{es:.2%}", delta_color="off")

d1, d2, d3, d4 = st.columns(4)
d1.metric("Annualized volatility", f"{m.annualized_volatility(port):.1%}")
d2.metric("Sharpe ratio", f"{m.sharpe_ratio(port):.2f}")
d3.metric("Max drawdown", f"{m.max_drawdown(port):.1%}")
d4.metric("Days of data", f"{len(port):,}")

tab1, tab2, tab3, tab4 = st.tabs(["Return distribution", "Risk breakdown", "Stress tests", "VaR backtest"])

with tab1:
    fig = px.histogram(port * 100, nbins=80, labels={"value": "Daily return (%)"}, opacity=0.8)
    fig.add_vline(x=-m.historical_var(port, confidence) * 100, line_dash="dash", line_color="red",
                  annotation_text="1-day historical VaR")
    fig.update_layout(showlegend=False, yaxis_title="Days")
    st.plotly_chart(fig, width="stretch")
    dd = m.drawdown_series(port) * 100
    st.plotly_chart(px.area(dd, labels={"value": "Drawdown (%)", "index": ""}, title="Drawdown")
                    .update_layout(showlegend=False), width="stretch")

with tab2:
    left, right = st.columns(2)
    rc = m.risk_contributions(asset_rets, w)
    breakdown = pd.DataFrame({"Weight": w, "Share of risk": rc.values}, index=tickers)
    left.plotly_chart(px.bar(breakdown, barmode="group", title="Weight vs. share of portfolio risk")
                      .update_layout(yaxis_tickformat=".0%"), width="stretch")
    right.plotly_chart(px.imshow(asset_rets.corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                                 zmin=-1, zmax=1, title="Correlation matrix"), width="stretch")

with tab3:
    st.write("Map each holding to an asset class, then see how the portfolio would fare in historical-style shocks.")
    cols = st.columns(len(tickers))
    classes = [cols[i].selectbox(t, ASSET_CLASSES, ASSET_CLASSES.index(guess_asset_class(t)), key=f"c_{t}")
               for i, t in enumerate(tickers)]
    stress = run_stress(w, classes, value)
    fig = go.Figure(go.Bar(x=stress["P&L ($)"], y=stress["Scenario"], orientation="h",
                           marker_color=np.where(stress["P&L ($)"] < 0, "#d62728", "#2ca02c")))
    fig.update_layout(xaxis_title="Portfolio P&L ($)", yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(stress.style.format({"Portfolio return": "{:.1%}", "P&L ($)": "${:,.0f}"}), hide_index=True)

with tab4:
    window = st.slider("Lookback window (days)", 100, 500, 250, 25)
    if len(port) <= window + 20:
        st.info("Not enough history for this window.")
    else:
        bt = backtest_var(port, window, confidence)
        b1, b2, b3 = st.columns(3)
        b1.metric("Breaches", f"{bt.n_breaches}", f"expected {bt.expected_breaches:.0f}", delta_color="off")
        b2.metric("Kupiec p-value", f"{bt.p_value:.3f}")
        b3.metric("Model verdict", "Pass" if bt.passes else "Reject")
        realized = port.loc[bt.var_series.index]
        fig = go.Figure()
        fig.add_scatter(x=realized.index, y=realized * 100, mode="lines", name="Daily return", line_width=1)
        fig.add_scatter(x=bt.var_series.index, y=-bt.var_series * 100, mode="lines", name="-VaR", line_color="red")
        hits = realized[bt.breaches]
        fig.add_scatter(x=hits.index, y=hits * 100, mode="markers", name="Breach", marker_color="black")
        fig.update_layout(yaxis_title="Return (%)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Rolling historical VaR uses only data before each day. The Kupiec test checks whether the "
                   "breach rate matches the confidence level (p > 0.05 means the model is not rejected).")
