
import numpy as np
import pandas as pd


def calculate_covariance(returns):
    """
    Calculate the sample covariance matrix of asset returns.

    Parameters
    ----------
    returns : pd.DataFrame
        DataFrame where columns represent assets
        and rows represent observations.

    Returns
    -------
    pd.DataFrame
        Sample covariance matrix.
    """
    return returns.cov()


def calculate_correlation(returns):
    """
    Calculate the correlation matrix of asset returns.

    Parameters
    ----------
    returns : pd.DataFrame
        DataFrame where columns represent assets
        and rows represent observations.

    Returns
    -------
    pd.DataFrame
        Correlation matrix.
    """
    return returns.corr()


def portfolio_volatility(weights, cov_matrix):
    """
    Calculate portfolio volatility.

    Parameters
    ----------
    weights : array-like
        Portfolio weights.
    cov_matrix : pd.DataFrame or np.ndarray
        Asset covariance matrix.

    Returns
    -------
    float
        Portfolio volatility.
    """
    weights = np.asarray(weights, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    portfolio_variance = weights @ cov_matrix @ weights

    return np.sqrt(portfolio_variance)


def marginal_contribution_to_risk(weights, cov_matrix):
    """
    Calculate marginal contribution to portfolio volatility.

    Returns
    -------
    np.ndarray
        Marginal contribution to risk for each asset.
    """
    weights = np.asarray(weights, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)

    portfolio_vol = portfolio_volatility(weights, cov_matrix)

    if portfolio_vol == 0:
        raise ValueError("Portfolio volatility is zero.")

    marginal_contributions = (cov_matrix @ weights) / portfolio_vol

    return marginal_contributions


