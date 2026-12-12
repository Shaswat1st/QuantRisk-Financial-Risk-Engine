
import numpy as np


def validate_weights(weights, n_assets):

    weights = np.asarray(weights, dtype=float)

    if weights.shape != (n_assets,):
        raise ValueError("Invalid weight dimensions")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights")

    if (weights < -1e-10).any():
        raise ValueError("Short selling is not allowed")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to one")

    return weights


def portfolio_returns(returns, weights):

    weights = validate_weights(
        weights,
        returns.shape[1]
    )

    return returns @ weights


def portfolio_metrics(
    weights,
    expected_returns,
    covariance,
    risk_free_rate=0.0
):

    expected_returns = np.asarray(
        expected_returns,
        dtype=float
    )

    covariance = np.asarray(
        covariance,
        dtype=float
    )

    weights = validate_weights(
        weights,
        len(expected_returns)
    )

    expected_return = float(
        weights @ expected_returns
    )

    variance = float(
        weights @ covariance @ weights
    )

    if variance < -1e-10:
        raise ValueError("Negative portfolio variance")

    volatility = np.sqrt(max(variance, 0))

    sharpe = (
        (expected_return - risk_free_rate)
        / volatility
        if volatility > 0
        else np.nan
    )

    return expected_return, volatility, sharpe


def risk_contributions(weights, covariance):

    covariance = np.asarray(
        covariance,
        dtype=float
    )

    weights = validate_weights(
        weights,
        covariance.shape[0]
    )

    variance = float(
        weights @ covariance @ weights
    )

    if variance <= 0:
        raise ValueError("Portfolio variance must be positive")

    volatility = np.sqrt(variance)

    marginal_risk = (
        covariance @ weights
    ) / volatility

    component_risk = (
        weights * marginal_risk
    )

    percentage_risk = (
        component_risk / volatility
    ) * 100

    return component_risk, percentage_risk
