"""Price data loading: live from Yahoo Finance, with an offline sample fallback."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_prices.csv"


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted close prices. Raises if nothing usable comes back."""
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("No price data returned")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    if prices.shape[1] == 1 and len(tickers) == 1:
        prices.columns = tickers
    prices = prices.dropna(how="all").ffill().dropna()
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"No data for: {', '.join(missing)}")
    return prices[tickers]


def load_sample_prices() -> pd.DataFrame:
    """Synthetic prices bundled with the repo so the app runs offline."""
    return pd.read_csv(SAMPLE_PATH, index_col=0, parse_dates=True)


def make_sample_prices(seed: int = 7, days: int = 1260) -> pd.DataFrame:
    """Generate correlated synthetic prices with a volatility shock (for demos and tests)."""
    rng = np.random.default_rng(seed)
    names = ["TECH", "BANK", "ENERGY", "BONDS", "GOLD"]
    mu = np.array([0.12, 0.08, 0.07, 0.03, 0.05]) / 252
    vol = np.array([0.28, 0.22, 0.30, 0.06, 0.15]) / np.sqrt(252)
    corr = np.array([
        [1.0, 0.6, 0.4, -0.2, 0.0],
        [0.6, 1.0, 0.5, -0.1, 0.0],
        [0.4, 0.5, 1.0, -0.1, 0.2],
        [-0.2, -0.1, -0.1, 1.0, 0.3],
        [0.0, 0.0, 0.2, 0.3, 1.0],
    ])
    cov = np.outer(vol, vol) * corr
    rets = rng.multivariate_normal(mu, cov, size=days)
    shock = slice(days // 2, days // 2 + 40)  # a crisis window: 3x volatility, negative drift
    rets[shock] = rng.multivariate_normal(mu - vol * 0.3, cov * 9, size=40)
    dates = pd.bdate_range("2021-01-04", periods=days)
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=names).round(4)
