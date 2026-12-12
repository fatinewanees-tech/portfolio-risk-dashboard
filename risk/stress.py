"""Scenario stress tests: apply asset-class shocks to the current portfolio."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Approximate peak-to-trough moves by asset class, for illustration.
SCENARIOS: dict[str, dict[str, float]] = {
    "2008 Financial Crisis": {"equity": -0.50, "financials": -0.75, "energy": -0.55, "bonds": 0.08, "gold": 0.05},
    "2020 COVID Crash": {"equity": -0.34, "financials": -0.40, "energy": -0.55, "bonds": 0.03, "gold": -0.03},
    "2022 Rate Shock": {"equity": -0.25, "financials": -0.20, "energy": 0.45, "bonds": -0.17, "gold": -0.02},
    "Tech Selloff (-30%)": {"equity": -0.30, "financials": -0.10, "energy": 0.0, "bonds": 0.02, "gold": 0.03},
}

ASSET_CLASSES = ["equity", "financials", "energy", "bonds", "gold"]

_HINTS = {
    "financials": {"BANK", "JPM", "BAC", "GS", "MS", "C", "WFC", "XLF", "RY", "TD", "BNS", "CM", "BMO"},
    "energy": {"ENERGY", "XOM", "CVX", "COP", "XLE", "SU", "CNQ", "ENB"},
    "bonds": {"BONDS", "TLT", "AGG", "BND", "IEF", "SHY", "LQD"},
    "gold": {"GOLD", "GLD", "IAU", "NEM"},
}


def guess_asset_class(ticker: str) -> str:
    t = ticker.upper().split(".")[0]
    for cls, names in _HINTS.items():
        if t in names:
            return cls
    return "equity"


def run_stress(weights, classes: list[str], portfolio_value: float) -> pd.DataFrame:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    rows = []
    for name, shocks in SCENARIOS.items():
        ret = float(sum(wi * shocks[c] for wi, c in zip(w, classes)))
        rows.append({"Scenario": name, "Portfolio return": ret, "P&L ($)": ret * portfolio_value})
    return pd.DataFrame(rows).sort_values("Portfolio return").reset_index(drop=True)
