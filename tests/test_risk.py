
import numpy as np

from src.analytics.risk import (
    portfolio_volatility,
    marginal_contribution_to_risk
)


def test_component_risk_sums_to_portfolio_volatility():
    cov = np.array([
        [0.04, 0.01],
        [0.01, 0.09]
    ])

    weights = np.array([0.5, 0.5])

    vol = portfolio_volatility(weights, cov)
    mcr = marginal_contribution_to_risk(weights, cov)

    component_risk = weights * mcr

    assert np.isclose(component_risk.sum(), vol)
