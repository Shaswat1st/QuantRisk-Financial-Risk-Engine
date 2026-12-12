
import numpy as np


def apply_stress(weights, shocks, capital):

    weights = np.asarray(weights, dtype=float)
    shocks = np.asarray(shocks, dtype=float)

    if weights.shape != shocks.shape:
        raise ValueError("Dimension mismatch")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights")

    if not np.isfinite(shocks).all():
        raise ValueError("Invalid shocks")

    if not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to one")

    if (weights < 0).any():
        raise ValueError("Negative weights not allowed")

    if (shocks < -1).any():
        raise ValueError("Asset loss cannot exceed 100%")

    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Capital must be positive")

    stressed_return = float(weights @ shocks)

    profit_loss = capital * stressed_return

    return {
        "Portfolio_Return_%": stressed_return * 100,
        "Profit_Loss_INR": profit_loss,
        "Loss_INR": -profit_loss,
        "Remaining_Capital_INR": capital + profit_loss
    }


def maximum_drawdown(returns):

    returns = np.asarray(returns, dtype=float)

    if returns.size == 0:
        raise ValueError("Empty returns")

    if not np.isfinite(returns).all():
        raise ValueError("Invalid returns")

    if (returns < -1).any():
        raise ValueError("Invalid simple returns")

    wealth = np.r_[
        1.0,
        np.cumprod(1 + returns)
    ]

    peak = np.maximum.accumulate(wealth)

    drawdowns = wealth / peak - 1

    return float(drawdowns.min())


def stressed_covariance(covariance, multiplier, rho):

    covariance = np.asarray(
        covariance,
        dtype=float
    )

    n = covariance.shape[0]

    if multiplier <= 0:
        raise ValueError("Invalid volatility multiplier")

    if not -1/(n-1) <= rho <= 1:
        raise ValueError("Invalid correlation")

    vol = np.sqrt(
        np.diag(covariance)
    ) * multiplier

    correlation = np.full(
        (n, n),
        rho
    )

    np.fill_diagonal(correlation, 1)

    return np.outer(vol, vol) * correlation
