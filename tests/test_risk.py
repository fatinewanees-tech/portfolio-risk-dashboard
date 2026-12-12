import numpy as np
import pandas as pd
import pytest

from risk import metrics as m
from risk.backtest import backtest_var, kupiec_pof
from risk.data import load_sample_prices, make_sample_prices
from risk.stress import guess_asset_class, run_stress


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0, 0.01, 100_000))


def test_var_matches_normal_quantile(normal_returns):
    # 95% one-day VaR of N(0, 1%) is 1.645%
    assert m.historical_var(normal_returns, 0.95) == pytest.approx(0.01645, rel=0.02)
    assert m.parametric_var(normal_returns, 0.95) == pytest.approx(0.01645, rel=0.02)


def test_var_scales_with_horizon(normal_returns):
    one = m.parametric_var(normal_returns, 0.99, 1)
    assert m.parametric_var(normal_returns, 0.99, 10) == pytest.approx(one * np.sqrt(10), rel=0.01)


def test_expected_shortfall_exceeds_var(normal_returns):
    assert m.expected_shortfall(normal_returns, 0.95) > m.historical_var(normal_returns, 0.95)


def test_monte_carlo_close_to_parametric():
    prices = load_sample_prices()
    rets = m.simple_returns(prices)
    w = np.ones(rets.shape[1])
    mc, sims = m.monte_carlo_var(rets, w, 0.95, n_sims=50_000)
    para = m.parametric_var(m.portfolio_returns(rets, w), 0.95)
    assert len(sims) == 50_000
    assert mc == pytest.approx(para, rel=0.1)


def test_risk_contributions_sum_to_one():
    rets = m.simple_returns(load_sample_prices())
    rc = m.risk_contributions(rets, [40, 20, 20, 10, 10])
    assert rc.sum() == pytest.approx(1.0)


def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20])
    assert m.max_drawdown(r) == pytest.approx(0.50)


def test_zero_weights_rejected():
    with pytest.raises(ValueError):
        m.normalize_weights([0, 0])


def test_kupiec_exact_rate_passes():
    stat, p = kupiec_pof(1000, 50, 0.95)
    assert stat == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0)


def test_kupiec_rejects_too_many_breaches():
    _, p = kupiec_pof(1000, 120, 0.95)
    assert p < 0.01


def test_backtest_on_iid_returns_passes(normal_returns):
    bt = backtest_var(normal_returns.iloc[:3000], 250, 0.95)
    assert bt.n_obs == 3000 - 250
    assert bt.passes


def test_stress_scenarios():
    df = run_stress([50, 50], ["equity", "bonds"], 100_000)
    crisis = df.set_index("Scenario").loc["2008 Financial Crisis", "Portfolio return"]
    assert crisis == pytest.approx(0.5 * -0.50 + 0.5 * 0.08)
    assert guess_asset_class("JPM") == "financials"
    assert guess_asset_class("AAPL") == "equity"


def test_sample_file_matches_generator():
    pd.testing.assert_frame_equal(load_sample_prices(), make_sample_prices(), check_freq=False, atol=1e-3)
