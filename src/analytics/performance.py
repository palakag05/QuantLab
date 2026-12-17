import numpy as np
import pandas as pd

TRADING_DAYS = 252

def calculate_wealth_index(returns):
    """
    Calculate the cumulative wealth index from periodic simple returns.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Periodic simple returns.

    Returns
    -------
    pd.Series or pd.DataFrame
        Wealth index, starting at 1.
    """
    return (1 + returns).cumprod()


def calculate_cumulative_returns(returns):
    """
    Calculate cumulative returns from periodic simple returns.
    """
    return calculate_wealth_index(returns) - 1


def calculate_cagr(returns, periods_per_year=TRADING_DAYS):
    """
    Calculate the compound annual growth rate.
    """
    wealth = calculate_wealth_index(returns)
    n_periods = len(returns)

    return wealth.iloc[-1] ** (periods_per_year / n_periods) - 1


def calculate_annualised_volatility(
    returns,
    periods_per_year=TRADING_DAYS
):
    """
    Calculate annualised standard deviation of returns.
    """
    return returns.std() * np.sqrt(periods_per_year)


def calculate_drawdown(returns):
    """
    Calculate the drawdown series from periodic returns.
    """
    wealth = calculate_wealth_index(returns)
    running_max = wealth.cummax()

    return wealth / running_max - 1


def calculate_max_drawdown(returns):
    """
    Calculate the maximum drawdown.
    """
    drawdown = calculate_drawdown(returns)

    return drawdown.min()


def calculate_sharpe_ratio(
    returns,
    rf_annual=0.04,
    periods_per_year=TRADING_DAYS
):
    rf_periodic = (1 + rf_annual) ** (1 / periods_per_year) - 1

    excess_returns = returns - rf_periodic

    return (
        excess_returns.mean()
        / excess_returns.std()
        * np.sqrt(periods_per_year)
    )


def calculate_sortino_ratio(
    returns,
    rf_annual=0.04,
    periods_per_year=TRADING_DAYS
):
    rf_periodic = (1 + rf_annual) ** (1 / periods_per_year) - 1

    excess_returns = returns - rf_periodic

    downside_returns = np.minimum(excess_returns, 0)

    downside_deviation = (
        np.sqrt((downside_returns ** 2).mean())
        * np.sqrt(periods_per_year)
    )

    annualised_excess_return = excess_returns.mean() * periods_per_year

    return annualised_excess_return / downside_deviation


def calculate_calmar_ratio(returns, periods_per_year=TRADING_DAYS):
    cagr = calculate_cagr(returns, periods_per_year)
    max_drawdown = calculate_max_drawdown(returns)

    return cagr / max_drawdown.abs()


def calculate_active_returns(returns, benchmark_returns):
    """
    Calculate periodic returns relative to a benchmark.
    """
    return returns.sub(benchmark_returns, axis=0)


def calculate_tracking_error(
    active_returns,
    periods_per_year=TRADING_DAYS
):
    """
    Calculate annualised tracking error.
    """
    return active_returns.std() * np.sqrt(periods_per_year)


def calculate_information_ratio(
    active_returns,
    periods_per_year=TRADING_DAYS
):
    """
    Calculate the information ratio.
    """
    annualised_active_return = active_returns.mean() * periods_per_year
    tracking_error = calculate_tracking_error(
        active_returns, periods_per_year
    )

    return annualised_active_return / tracking_error