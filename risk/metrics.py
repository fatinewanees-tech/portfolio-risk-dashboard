"""Core risk metrics. Losses are reported as positive numbers (fraction of portfolio value)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    w = normalize_weights(weights)
    return pd.Series(returns.values @ w, index=returns.index, name="portfolio")


def normalize_weights(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.sum() == 0:
        raise ValueError("Weights must not sum to zero")
    return w / w.sum()


def historical_var(returns: pd.Series, confidence: float = 0.95, horizon: int = 1) -> float:
    """Empirical quantile of losses, scaled by sqrt(horizon)."""
    return float(-np.percentile(returns, 100 * (1 - confidence)) * np.sqrt(horizon))


def parametric_var(returns: pd.Series, confidence: float = 0.95, horizon: int = 1) -> float:
    """Variance-covariance (normal) VaR."""
    mu, sigma = returns.mean(), returns.std(ddof=1)
    z = stats.norm.ppf(1 - confidence)
    return float(-(mu * horizon + z * sigma * np.sqrt(horizon)))


def monte_carlo_var(
    asset_returns: pd.DataFrame,
    weights,
    confidence: float = 0.95,
    horizon: int = 1,
    n_sims: int = 20_000,
    seed: int | None = 42,
) -> tuple[float, np.ndarray]:
    """Simulate correlated multivariate-normal asset returns; return VaR and simulated P&L."""
    w = normalize_weights(weights)
    rng = np.random.default_rng(seed)
    mu = asset_returns.mean().values * horizon
    cov = asset_returns.cov().values * horizon
    sims = rng.multivariate_normal(mu, cov, size=n_sims) @ w
    return float(-np.percentile(sims, 100 * (1 - confidence))), sims


def expected_shortfall(returns, confidence: float = 0.95) -> float:
    """CVaR: average loss on days worse than the VaR threshold."""
    r = np.asarray(returns)
    cutoff = np.percentile(r, 100 * (1 - confidence))
    return float(-r[r <= cutoff].mean())


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / TRADING_DAYS
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((1 - wealth / wealth.cummax()).max())


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def risk_contributions(asset_returns: pd.DataFrame, weights) -> pd.Series:
    """Each asset's share of portfolio variance (sums to 1)."""
    w = normalize_weights(weights)
    cov = asset_returns.cov().values
    port_var = w @ cov @ w
    contrib = w * (cov @ w) / port_var
    return pd.Series(contrib, index=asset_returns.columns)
