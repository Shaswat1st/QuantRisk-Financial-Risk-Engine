
import numpy as np

from scipy.stats import norm
from datetime import datetime, timezone


class RealTimeRiskEngine:

    def __init__(
        self,
        initial_price,
        daily_mean,
        daily_volatility,
        capital=100000,
        trading_seconds=22500,
        seed=42
    ):

        values = [
            initial_price,
            daily_mean,
            daily_volatility,
            capital,
            trading_seconds
        ]

        if not np.isfinite(values).all():
            raise ValueError("Invalid initial parameters")

        if min(
            initial_price,
            daily_volatility,
            capital,
            trading_seconds
        ) <= 0:
            raise ValueError("Parameters must be positive")

        self.price = float(initial_price)
        self.initial_price = float(initial_price)
        self.capital = float(capital)

        self.trading_seconds = trading_seconds

        # Convert daily estimates to one-second units
        self.mean = daily_mean / trading_seconds

        self.base_variance = (
            daily_volatility**2 / trading_seconds
        )

        self.ewma_variance = self.base_variance

        self.garch_variance = self.base_variance

        # Illustrative intraday parameters
        self.decay = 0.97
        self.alpha = 0.05
        self.beta = 0.93

        self.omega = (
            (1-self.alpha-self.beta)
            * self.base_variance
        )

        self.rng = np.random.default_rng(seed)

        self.tick = 0

    def simulate_price(self, volatility_multiplier=1.0):

        if (
            not np.isfinite(volatility_multiplier)
            or volatility_multiplier <= 0
        ):
            raise ValueError("Invalid volatility multiplier")

        shock = self.rng.normal()

        simulated_return = (
            self.mean
            + np.sqrt(self.base_variance)
            * volatility_multiplier
            * shock
        )

        return float(
            self.price * np.exp(simulated_return)
        )

    def calculate_risk(
        self,
        variance,
        confidence=0.95,
        horizon_seconds=60
    ):

        if not 0 < confidence < 1:
            raise ValueError("Invalid confidence")

        if horizon_seconds <= 0:
            raise ValueError("Invalid horizon")

        if not np.isfinite(variance) or variance < 0:
            raise ValueError("Invalid variance")

        # Constant conditional variance approximation
        mu = self.mean * horizon_seconds

        sigma = np.sqrt(
            variance * horizon_seconds
        )

        alpha = 1-confidence
        z = norm.ppf(alpha)

        # Exact simple loss transformation
        var = -np.expm1(mu + sigma*z)

        es = 1 - (
            np.exp(mu + 0.5*sigma**2)
            * norm.cdf(z-sigma)
            / alpha
        )

        return float(var), float(es)

    def update(self, new_price):

        if not np.isfinite(new_price) or new_price <= 0:
            raise ValueError("Invalid incoming price")

        previous_price = self.price

        log_return = np.log(
            new_price / previous_price
        )

        # Forecast recorded before observing the new return
        prior_var, _ = self.calculate_risk(
            self.garch_variance,
            confidence=0.99,
            horizon_seconds=1
        )

        actual_loss = 1 - new_price / previous_price

        breach = actual_loss > prior_var

        # Recursive EWMA update
        self.ewma_variance = (
            self.decay * self.ewma_variance
            + (1-self.decay) * log_return**2
        )

        residual = log_return - self.mean

        # Recursive GARCH-style update
        self.garch_variance = (
            self.omega
            + self.alpha * residual**2
            + self.beta * self.garch_variance
        )

        self.price = float(new_price)
        self.tick += 1

        var95, es95 = self.calculate_risk(
            self.garch_variance,
            confidence=0.95,
            horizon_seconds=60
        )

        var99, es99 = self.calculate_risk(
            self.garch_variance,
            confidence=0.99,
            horizon_seconds=60
        )

        volatility_ratio = np.sqrt(
            self.garch_variance
            / self.base_variance
        )

        if volatility_ratio >= 3:
            alert = "CRITICAL"

        elif breach or volatility_ratio >= 2:
            alert = "HIGH"

        elif volatility_ratio >= 1.5:
            alert = "MODERATE"

        else:
            alert = "NORMAL"

        # Fixed quantity of shares held
        current_capital = (
            self.capital
            * self.price
            / self.initial_price
        )

        return {
            "Timestamp_UTC":
                datetime.now(timezone.utc).isoformat(),

            "Tick": self.tick,

            "Price": self.price,

            "Log_Return_%":
                log_return * 100,

            "EWMA_1s_Volatility_%":
                np.sqrt(self.ewma_variance) * 100,

            "GARCH_1s_Volatility_%":
                np.sqrt(self.garch_variance) * 100,

            "Volatility_Ratio":
                volatility_ratio,

            "VaR_95_1min_%": var95 * 100,

            "ES_95_1min_%": es95 * 100,

            "VaR_99_1min_%": var99 * 100,

            "ES_99_1min_%": es99 * 100,

            "VaR_95_1min_INR":
                var95 * current_capital,

            "ES_95_1min_INR":
                es95 * current_capital,

            "VaR_99_1min_INR":
                var99 * current_capital,

            "ES_99_1min_INR":
                es99 * current_capital,

            "Prior_VaR_99_1s_%":
                prior_var * 100,

            "Actual_Loss_1s_%":
                actual_loss * 100,

            "VaR_Breach": bool(breach),

            "Portfolio_Value_INR":
                current_capital,

            "Alert": alert
        }
