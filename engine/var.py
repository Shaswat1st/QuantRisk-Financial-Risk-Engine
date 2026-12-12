import numpy as np
from scipy.stats import norm

def empirical_risk(losses, confidence=0.95):

    losses = np.asarray(losses, dtype=float)

    if losses.size == 0:
        raise ValueError("Empty loss dataset")

    if not np.isfinite(losses).all():
        raise ValueError("Invalid loss observations")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")

    sorted_losses = np.sort(losses)[::-1]

    # Empirical loss quantile
    var = np.quantile(
        losses,
        confidence,
        method="inverted_cdf"
    )

    # Exact fractional weighting of the empirical tail
    tail_count = (1-confidence) * len(losses)

    full_count = int(np.floor(tail_count))
    fraction = tail_count - full_count

    tail_sum = sorted_losses[:full_count].sum()

    if fraction > 0:
        tail_sum += fraction * sorted_losses[full_count]

    es = tail_sum / tail_count

    return float(var), float(es)


def historical_var_es(returns, confidence=0.95):

    losses = -np.asarray(returns, dtype=float)

    return empirical_risk(losses, confidence)


def parametric_var_es(returns, confidence=0.95):

    returns = np.asarray(returns, dtype=float)

    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    z = norm.ppf(confidence)

    var = -mu + z * sigma

    es = (
        -mu
        + sigma * norm.pdf(z) / (1-confidence)
    )

    return float(var), float(es)


def monte_carlo_var_es(
    returns,
    confidence=0.95,
    simulations=100000,
    seed=42
):

    returns = np.asarray(returns, dtype=float)

    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    rng = np.random.default_rng(seed)

    simulated_returns = rng.normal(
        loc=mu,
        scale=sigma,
        size=simulations
    )

    simulated_losses = -simulated_returns

    var, es = empirical_risk(
        simulated_losses,
        confidence
    )

    return var, es, simulated_losses


