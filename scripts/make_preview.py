"""Render docs/preview.png from the offline sample (used in the README)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from risk import metrics as m
from risk.backtest import backtest_var
from risk.data import load_sample_prices
from risk.stress import guess_asset_class, run_stress

prices = load_sample_prices()
rets = m.simple_returns(prices)
w = m.normalize_weights([30, 20, 15, 25, 10])
port = m.portfolio_returns(rets, w)
var = m.historical_var(port, 0.95)

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(2, 2, figsize=(13, 8))

ax[0, 0].hist(port * 100, bins=80, color="#4c78a8", alpha=0.85)
ax[0, 0].axvline(-var * 100, color="red", ls="--", label=f"95% VaR = {var:.2%}")
ax[0, 0].set(title="Daily return distribution", xlabel="Return (%)", ylabel="Days")
ax[0, 0].legend()

bt = backtest_var(port, 250, 0.95)
r = port.loc[bt.var_series.index]
ax[0, 1].plot(r.index, r * 100, lw=0.7, color="#4c78a8", label="Daily return")
ax[0, 1].plot(bt.var_series.index, -bt.var_series * 100, color="red", label="-VaR (rolling)")
ax[0, 1].scatter(r[bt.breaches].index, r[bt.breaches] * 100, s=10, color="black", label="Breach", zorder=3)
ax[0, 1].set(title=f"VaR backtest: {bt.n_breaches} breaches, Kupiec p = {bt.p_value:.2f}", ylabel="Return (%)")
ax[0, 1].legend(loc="lower left", fontsize=8)

rc = m.risk_contributions(rets, w)
x = np.arange(len(w))
ax[1, 0].bar(x - 0.2, w * 100, 0.4, label="Weight")
ax[1, 0].bar(x + 0.2, rc * 100, 0.4, label="Share of risk")
ax[1, 0].set_xticks(x, rets.columns)
ax[1, 0].set(title="Weight vs. risk contribution", ylabel="%")
ax[1, 0].legend()

st = run_stress(w, [guess_asset_class(t) for t in rets.columns], 100_000)
ax[1, 1].barh(st["Scenario"], st["P&L ($)"], color=np.where(st["P&L ($)"] < 0, "#d62728", "#2ca02c"))
ax[1, 1].set(title="Stress test P&L on $100,000", xlabel="$")

fig.suptitle("Portfolio Risk Dashboard (offline sample data)", fontsize=15, weight="bold")
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "docs" / "preview.png"
fig.savefig(out, dpi=110)
print("wrote", out)
