
import numpy as np

from scipy.stats import chi2, binomtest
from scipy.special import xlogy


def kupiec_test(
    violations,
    observations,
    confidence=0.95,
    significance=0.05
):

    n = int(observations)
    x = int(violations)

    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Invalid breach observations")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")

    p = 1 - confidence
    observed_rate = x / n

    # Numerically stable log likelihood
    null_log_likelihood = (
        xlogy(x, p)
        + xlogy(n-x, 1-p)
    )

    alternative_log_likelihood = (
        xlogy(x, observed_rate)
        + xlogy(n-x, 1-observed_rate)
    )

    lr_statistic = max(
        0.0,
        2 * (
            alternative_log_likelihood
            - null_log_likelihood
        )
    )

    p_value = float(
        chi2.sf(lr_statistic, df=1)
    )

    exact_p_value = float(
        binomtest(
            x,
            n,
            p=p,
            alternative="two-sided"
        ).pvalue
    )

    return {
        "Observations": n,
        "Expected_Breaches": n*p,
        "Actual_Breaches": x,
        "Expected_Breach_Rate": p,
        "Actual_Breach_Rate": observed_rate,
        "Kupiec_LR": lr_statistic,
        "P_Value": p_value,
        "Exact_Binomial_P_Value": exact_p_value,
        "Decision": (
            "Fail to Reject H0"
            if p_value >= significance
            else "Reject H0"
        )
    }


def quantile_loss(actual_losses, predicted_var, confidence):

    actual_losses = np.asarray(actual_losses)
    predicted_var = np.asarray(predicted_var)

    errors = actual_losses - predicted_var

    return float(
        np.mean(
            np.maximum(
                confidence * errors,
                (confidence - 1) * errors
            )
        )
    )
