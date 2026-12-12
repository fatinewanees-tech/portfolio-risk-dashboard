"""Rolling VaR backtest with the Kupiec proportion-of-failures test."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class BacktestResult:
    var_series: pd.Series
    breaches: pd.Series
    n_obs: int
    n_breaches: int
    expected_breaches: float
    kupiec_stat: float
    p_value: float

    @property
    def passes(self) -> bool:
        return self.p_value > 0.05


def rolling_historical_var(returns: pd.Series, window: int = 250, confidence: float = 0.95) -> pd.Series:
    """VaR for each day, estimated only from the prior `window` days (no look-ahead)."""
    q = returns.rolling(window).quantile(1 - confidence).shift(1)
    return (-q).dropna()


def kupiec_pof(n_obs: int, n_breaches: int, confidence: float) -> tuple[float, float]:
    """Likelihood-ratio test that the breach rate equals 1 - confidence."""
    p = 1 - confidence
    x, n = n_breaches, n_obs
    if n == 0:
        return 0.0, 1.0
    phat = x / n

    def ll(prob: float) -> float:
        a = (n - x) * np.log(1 - prob) if x < n else 0.0
        b = x * np.log(prob) if x > 0 else 0.0
        return a + b

    stat = -2 * (ll(p) - ll(phat)) if 0 < phat < 1 else -2 * (ll(p) - 0.0)
    return float(stat), float(1 - stats.chi2.cdf(stat, df=1))


def backtest_var(returns: pd.Series, window: int = 250, confidence: float = 0.95) -> BacktestResult:
    var = rolling_historical_var(returns, window, confidence)
    realized = returns.loc[var.index]
    breaches = realized < -var
    n, x = len(var), int(breaches.sum())
    stat, pval = kupiec_pof(n, x, confidence)
    return BacktestResult(var, breaches, n, x, n * (1 - confidence), stat, pval)
