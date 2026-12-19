import numpy as np
import pandas as pd
import pytest

from src.data.loader import (
    validate_price_data,
    calculate_returns
)


def test_calculate_simple_returns():
    prices = pd.DataFrame({
        "SPY": [100, 110, 121]
    })

    returns = calculate_returns(prices)

    expected = [0.10, 0.10]

    assert np.allclose(returns["SPY"], expected)


def test_calculate_log_returns():
    prices = pd.DataFrame({
        "SPY": [100, 110]
    })

    returns = calculate_returns(prices, method="log")

    expected = np.log(1.10)

    assert np.isclose(returns.iloc[0, 0], expected)


def test_invalid_return_method():
    prices = pd.DataFrame({
        "SPY": [100, 110]
    })

    with pytest.raises(ValueError):
        calculate_returns(prices, method="invalid")


def test_duplicate_dates():
    dates = pd.to_datetime([
        "2025-01-01",
        "2025-01-01"
    ])

    prices = pd.DataFrame(
        {"SPY": [100, 101]},
        index=dates
    )

    with pytest.raises(ValueError):
        validate_price_data(prices)


def test_missing_prices():
    prices = pd.DataFrame({
        "SPY": [100, np.nan, 102]
    }, index=pd.date_range("2025-01-01", periods=3))

    with pytest.raises(ValueError):
        validate_price_data(prices)