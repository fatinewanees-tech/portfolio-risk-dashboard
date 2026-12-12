# Portfolio Risk Dashboard

[![tests](https://github.com/fatinewanees-tech/portfolio-risk-dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/fatinewanees-tech/portfolio-risk-dashboard/actions/workflows/tests.yml)

An interactive web app that measures the downside risk of a stock portfolio the way a bank risk desk would: **Value at Risk (VaR)** three ways, **Expected Shortfall**, **scenario stress tests**, and a **VaR backtest** with the Kupiec statistical test.

Enter any tickers and weights, pick a confidence level and horizon, and the dashboard pulls live prices from Yahoo Finance and recalculates everything. It also ships with an offline sample dataset, so it runs with no internet connection.

![Dashboard preview](docs/preview.png)

## What it calculates

| Metric | Method |
| --- | --- |
| Historical VaR | Empirical loss quantile of past daily returns, scaled by √horizon |
| Parametric VaR | Variance-covariance (normal) approach |
| Monte Carlo VaR | 20,000 simulated portfolio returns from the assets' correlated covariance matrix |
| Expected Shortfall (CVaR) | Average loss on days worse than the VaR threshold |
| Risk contribution | Each holding's share of total portfolio variance |
| Stress tests | Portfolio P&L under 2008, COVID-2020, 2022 rate shock and tech-selloff scenarios |
| VaR backtest | Rolling 250-day VaR with no look-ahead, breach count, and Kupiec proportion-of-failures test |
| Performance | Annualized volatility, Sharpe ratio, max drawdown, correlation matrix |

## Why the backtest matters

A VaR number is only useful if it is right about as often as it claims. At 95% confidence the portfolio should lose more than VaR on about 5% of days. The backtest counts the actual breaches and the Kupiec likelihood-ratio test checks whether the gap from 5% is statistically significant. This is the same idea regulators use (the Basel "traffic light" test) to judge banks' internal risk models.

## Run it

Works on Python 3.10 through 3.14 (tested in CI on Linux and on Windows with 3.14).

**Windows:** double-click `run.bat`, or in a terminal in the project folder:

```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

**macOS / Linux:**

```bash
git clone https://github.com/fatinewanees-tech/portfolio-risk-dashboard.git
cd portfolio-risk-dashboard
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens in your browser at http://localhost:8501. Run the tests with `py -m pytest` (or `pytest`).

To host it for free, deploy the repo on [Streamlit Community Cloud](https://streamlit.io/cloud) with `app.py` as the entry point.

**If pip says "No matching distribution found":** your pip is probably pointed at a package index other than PyPI. Check with `py -m pip config list`, then install straight from PyPI:

```
py -m pip install --upgrade pip
py -m pip install -r requirements.txt --index-url https://pypi.org/simple --no-cache-dir
```

## Project layout

```
app.py              Streamlit dashboard (UI only)
risk/metrics.py     VaR, Expected Shortfall, volatility, Sharpe, drawdown, risk contributions
risk/backtest.py    Rolling VaR and Kupiec test
risk/stress.py      Scenario definitions and stress P&L
risk/data.py        Yahoo Finance loader and offline sample data
tests/              Unit tests (VaR against known normal quantiles, Kupiec edge cases, etc.)
```

## Limitations

- Historical and parametric VaR assume the past is a guide to the future; parametric VaR also assumes normal returns, which understates fat tails (compare it with Expected Shortfall).
- Stress scenarios are approximate asset-class moves for illustration, not a replay of exact historical prices.
- Multi-day VaR uses square-root-of-time scaling.

## Tech

Python, pandas, NumPy, SciPy, Plotly, Streamlit, yfinance, pytest, GitHub Actions.
