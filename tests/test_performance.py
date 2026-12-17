import numpy as np
import pandas as pd

from src.analytics.performance import (
    calculate_wealth_index,
    calculate_cumulative_returns,
    calculate_max_drawdown,
    calculate_active_returns,
    calculate_tracking_error
)


def test_wealth_index():
    returns = pd.Series([0.10, -0.10])

    wealth = calculate_wealth_index(returns)

    assert np.isclose(wealth.iloc[-1], 0.99)


def test_cumulative_returns():
    returns = pd.Series([0.10, -0.10])

    cumulative = calculate_cumulative_returns(returns)

    assert np.isclose(cumulative.iloc[-1], -0.01)


def test_max_drawdown():
    returns = pd.Series([0.20, -0.25])

    max_dd = calculate_max_drawdown(returns)

    assert np.isclose(max_dd, -0.25)


def test_active_returns():
    portfolio = pd.Series([0.02, 0.01])
    benchmark = pd.Series([0.01, 0.03])

    active = calculate_active_returns(portfolio, benchmark)

    assert np.allclose(active, [0.01, -0.02])


def test_tracking_error():
    active = pd.Series([0.01, -0.01, 0.02, -0.02])

    te = calculate_tracking_error(active)

    expected = active.std() * np.sqrt(252)

    assert np.isclose(te, expected)