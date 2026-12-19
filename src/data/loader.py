import numpy as np
import pandas as pd


def load_price_data(filepath):
    """
    Load ETF price data from a CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Price data indexed by date.
    """

    prices = pd.read_csv(filepath)

    prices["Date"] = pd.to_datetime(prices["Date"])

    prices = prices.set_index("Date")

    prices = prices.sort_index()

    return prices


def validate_price_data(prices):
    """
    Validate ETF price data.

    Raises
    ------
    ValueError
        If the dataset contains invalid dates, duplicates,
        missing values, or non-positive prices.
    """

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Index must be a DatetimeIndex.")

    if prices.index.has_duplicates:
        raise ValueError("Duplicate dates found.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted.")

    if prices.isna().any().any():
        raise ValueError("Missing price values found.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    return True


def calculate_returns(prices, method="simple"):
    """
    Calculate periodic returns from price data.

    Parameters
    ----------
    prices : pd.DataFrame
        ETF price data.
    method : str
        Either 'simple' or 'log'.

    Returns
    -------
    pd.DataFrame
        Periodic returns.
    """

    if method == "simple":
        returns = prices.pct_change(fill_method=None)

    elif method == "log":
        returns = np.log(prices / prices.shift(1))

    else:
        raise ValueError("Method must be 'simple' or 'log'.")

    return returns.dropna()