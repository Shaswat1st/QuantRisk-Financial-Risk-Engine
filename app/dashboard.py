
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from scipy.stats import norm

from engine.var import (
    historical_var_es,
    parametric_var_es,
    monte_carlo_var_es
)

from engine.portfolio import (
    portfolio_metrics,
    risk_contributions
)

from engine.backtesting import kupiec_test
from engine.stress import apply_stress
from engine.realtime import RealTimeRiskEngine
from engine.kraken_feed import fetch_live_trades


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="QuantRisk | Financial Risk Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ASSETS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS"
]

ALL_ASSETS = ["^NSEI"] + ASSETS

NAMES = {
    "^NSEI": "Nifty 50",
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "TCS",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys"
}


@st.cache_data
def load_csv(filename, indexed=False):

    path = ROOT / filename

    return pd.read_csv(
        path,
        index_col=0 if indexed else None
    )


prices = load_csv("data/clean_prices.csv", True)
prices.index = pd.to_datetime(prices.index)

returns = load_csv("data/simple_returns.csv", True)
returns.index = pd.to_datetime(returns.index)

log_returns = load_csv("data/log_returns.csv", True)
log_returns.index = pd.to_datetime(log_returns.index)

vol_forecasts = load_csv(
    "results/latest_volatility_forecasts.csv",
    True
)


def money(value):
    return f"₹{value:,.2f}"


def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=15, r=15, t=55, b=15)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_table(data, filename):

    st.download_button(
        "Download CSV",
        data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=filename
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 QuantRisk")

st.sidebar.caption(
    "Financial Risk & Volatility Engine"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Risk Monitor",
        "Portfolio Analytics",
        "Statistical Backtesting",
        "Stress Testing"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "BS-MS Mathematics and Data Science"
)

st.sidebar.caption(
    "Harcourt Butler Technical University"
)

st.sidebar.caption(
    "Developed by Shashwat Srivastava"
)

st.sidebar.divider()

st.sidebar.info(
    "Academic research application. "
    "Not a financial advisory or trading system."
)


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.title("Financial Risk & Volatility Engine")

    st.markdown(
        "### Quantitative financial risk research "
        "and real-time monitoring"
    )

    st.write(
        "An integrated financial analytics platform "
        "for volatility forecasting, portfolio risk, "
        "statistical validation and crisis analysis."
    )

    a, b, c, d = st.columns(4)

    a.metric("Historical instruments", len(ALL_ASSETS))

    b.metric("Trading observations", len(returns))

    c.metric("Daily volatility models", 3)

    d.metric("VaR models evaluated", 4)

    st.caption(
        f"Historical data: "
        f"{prices.index.min().date()} to "
        f"{prices.index.max().date()}"
    )

    st.subheader("Historical market performance")

    selected = st.multiselect(
        "Select instruments",
        ALL_ASSETS,
        default=ALL_ASSETS,
        format_func=lambda x: NAMES[x]
    )

    if selected:

        p = prices[selected].dropna()

        if not p.empty:

            normalized = p.div(p.iloc[0]) * 100

            fig = px.line(
                normalized,
                title="Normalized Historical Prices"
            )

            fig.update_yaxes(
                title="Normalized price (Base = 100)"
            )

            show_chart(fig)

    st.subheader("Next trading-day volatility forecasts")

    st.dataframe(
        vol_forecasts.round(4),
        use_container_width=True
    )

    st.subheader("Daily volatility model comparison")

    volatility = load_csv(
        "results/volatility_comparison.csv",
        True
    )

    volatility.index = pd.to_datetime(
        volatility.index
    )

    show_chart(
        px.line(
            volatility,
            title="Historical Volatility Estimates"
        )
    )

    st.caption(
        "Full-sample descriptive estimates; "
        "not an out-of-sample backtest."
    )

    st.subheader("Out-of-sample volatility performance")

    performance = load_csv(
        "results/model_performance.csv"
    )

    show_chart(
        px.bar(
            performance,
            x="Asset",
            y="QLIKE",
            color="Model",
            barmode="group",
            title="Volatility Forecast Quantile-Likelihood Loss"
        )
    )

    st.dataframe(
        performance.round(5),
        use_container_width=True
    )

    st.subheader("Latest daily financial risk")

    daily_risk = load_csv(
        "results/var_es_results.csv"
    )

    st.dataframe(
        daily_risk.round(4),
        use_container_width=True
    )

    st.subheader("Dynamic daily GARCH risk forecasts")

    st.dataframe(
        load_csv(
            "results/dynamic_garch_risk.csv"
        ).round(4),
        use_container_width=True
    )

    st.subheader("Research methodology")

    st.markdown("""
    - Historical financial data collection
    - Logarithmic and simple return calculation
    - Rolling, EWMA and GARCH volatility modelling
    - Historical, Gaussian and Monte Carlo risk
    - Portfolio covariance and optimisation
    - Out-of-sample statistical validation
    - Historical and hypothetical stress testing
    - Real-time simulation and genuine live trade ingestion
    """)


# ==========================================
# PAGE 2: LIVE RISK MONITOR
# ==========================================

elif page == "Live Risk Monitor":

    st.title("Live Financial Risk Monitor")

    mode = st.radio(
        "Data source",
        [
            "Simulated NSE Risk Engine",
            "Genuine Kraken Live Prices"
        ],
        horizontal=True
    )

    if mode == "Simulated NSE Risk Engine":

        st.info(
            "SIMULATION MODE: Prices are generated "
            "mathematically from historical parameters. "
            "These are not actual live NSE prices."
        )

        a, b, c = st.columns(3)

        asset = a.selectbox(
            "Select instrument",
            ALL_ASSETS,
            format_func=lambda x: NAMES[x]
        )

        capital = b.number_input(
            "Initial investment (INR)",
            min_value=1000,
            value=100000,
            step=10000
        )

        multiplier = c.slider(
            "Market volatility multiplier",
            1.0,
            6.0,
            1.0,
            0.5
        )

        signature = (asset, capital)

        if (
            "sim_engine" not in st.session_state
            or st.session_state.get("sim_signature")
            != signature
        ):

            st.session_state.sim_engine = (
                RealTimeRiskEngine(
                    initial_price=float(
                        prices[asset].dropna().iloc[-1]
                    ),
                    daily_mean=float(
                        log_returns[asset].tail(252).mean()
                    ),
                    daily_volatility=float(
                        vol_forecasts.loc[
                            asset,
                            "GARCH_Daily_Volatility_%"
                        ] / 100
                    ),
                    capital=capital,
                    seed=42
                )
            )

            st.session_state.sim_signature = signature
            st.session_state.sim_records = []
            st.session_state.sim_running = False

        x, y, z = st.columns(3)

        if x.button("Start simulation"):

            st.session_state.sim_running = True

        if y.button("Pause simulation"):

            st.session_state.sim_running = False

        if z.button("Reset simulation"):

            del st.session_state.sim_engine
            st.rerun()

        @st.fragment(run_every=1.0)

        def simulation_monitor():

            engine = st.session_state.sim_engine

            if st.session_state.sim_running:

                new_price = engine.simulate_price(
                    volatility_multiplier=multiplier
                )

                result = engine.update(new_price)

                st.session_state.sim_records.append(
                    result
                )

                st.session_state.sim_records = (
                    st.session_state.sim_records[-1000:]
                )

            data = pd.DataFrame(
                st.session_state.sim_records
            )

            if data.empty:

                st.info(
                    "Press Start simulation to begin."
                )

                return

            latest = data.iloc[-1]

            a, b, c, d = st.columns(4)

            a.metric(
                "Simulated price",
                money(latest["Price"])
            )

            b.metric(
                "Portfolio value",
                money(latest["Portfolio_Value_INR"])
            )

            c.metric(
                "95% one-minute VaR",
                money(latest["VaR_95_1min_INR"])
            )

            d.metric(
                "95% one-minute ES",
                money(latest["ES_95_1min_INR"])
            )

            alert = latest["Alert"]

            if alert == "CRITICAL":

                st.error("CRITICAL RISK ALERT")

            elif alert in ["HIGH", "MODERATE"]:

                st.warning(f"{alert} RISK ALERT")

            else:

                st.success("NORMAL MARKET RISK")

            st.caption(
                f"Simulation tick: {latest['Tick']} | "
                f"Volatility ratio: "
                f"{latest['Volatility_Ratio']:.2f}x"
            )

            show_chart(
                px.line(
                    data,
                    x="Tick",
                    y="Price",
                    title="Simulated Price Stream"
                )
            )

            a, b = st.columns(2)

            with a:

                show_chart(
                    px.line(
                        data,
                        x="Tick",
                        y=[
                            "EWMA_1s_Volatility_%",
                            "GARCH_1s_Volatility_%"
                        ],
                        title="Recursive Volatility"
                    )
                )

            with b:

                show_chart(
                    px.line(
                        data,
                        x="Tick",
                        y=[
                            "VaR_95_1min_INR",
                            "ES_95_1min_INR",
                            "VaR_99_1min_INR",
                            "ES_99_1min_INR"
                        ],
                        title="Dynamic One-Minute Risk"
                    )
                )

            st.subheader("Recent risk alerts")

            alerts = data[data["Alert"] != "NORMAL"]

            st.dataframe(
                alerts.tail(10),
                use_container_width=True
            )

            download_table(
                data,
                "simulation_risk_log.csv"
            )

        simulation_monitor()

        st.caption(
            "One-second simulated observations. "
            "The one-minute risk horizon uses an "
            "approximate constant-variance assumption."
        )

    else:

        st.info(
            "GENUINE LIVE DATA: Public cryptocurrency "
            "trade observations received from Kraken."
        )

        symbol = st.selectbox(
            "Cryptocurrency",
            ["BTC/USD", "ETH/USD"]
        )

        if (
            st.session_state.get("kraken_symbol")
            != symbol
        ):

            st.session_state.kraken_symbol = symbol
            st.session_state.kraken_data = pd.DataFrame()
            st.session_state.kraken_running = False

        a, b, c = st.columns(3)

        if a.button("Start live feed"):

            st.session_state.kraken_running = True

        if b.button("Stop live feed"):

            st.session_state.kraken_running = False

        if c.button("Clear trade history"):

            st.session_state.kraken_data = pd.DataFrame()

        @st.fragment(run_every=5.0)

        def kraken_monitor():

            if st.session_state.kraken_running:

                batch, error = fetch_live_trades(
                    symbol=symbol,
                    max_trades=20,
                    timeout=4
                )

                if not batch.empty:

                    existing = st.session_state.kraken_data

                    combined = pd.concat(
                        [existing, batch],
                        ignore_index=True
                    )

                    known_ids = combined[
                        combined["Trade_ID"].notna()
                    ].drop_duplicates(
                        subset=["Asset", "Trade_ID"]
                    )

                    unknown_ids = combined[
                        combined["Trade_ID"].isna()
                    ]

                    combined = pd.concat(
                        [known_ids, unknown_ids]
                    ).sort_values("Timestamp_UTC")

                    st.session_state.kraken_data = (
                        combined.tail(1000)
                        .reset_index(drop=True)
                    )

                    st.success(
                        "Live trades received successfully."
                    )

                elif error:

                    st.warning(
                        f"No new trades received: {error}"
                    )

                else:

                    st.warning(
                        "Waiting for new trade observations."
                    )

            else:

                st.caption("Live feed paused.")

            data = st.session_state.kraken_data

            if data.empty:

                st.info(
                    "Start the live feed to receive prices."
                )

                return

            latest = data.iloc[-1]

            a, b, c = st.columns(3)

            a.metric(
                "Last received price",
                f"${latest['Price_USD']:,.2f}"
            )

            b.metric(
                "Stored trades",
                len(data)
            )

            c.metric(
                "Observed price change",
                f"{(latest['Price_USD'] / data.iloc[0]['Price_USD'] - 1)*100:.4f}%"
            )

            st.caption(
                f"Last exchange timestamp: "
                f"{latest['Timestamp_UTC']}"
            )

            show_chart(
                px.line(
                    data,
                    x="Timestamp_UTC",
                    y="Price_USD",
                    title=f"{symbol} — Received Live Trades"
                )
            )

            st.dataframe(
                data.tail(20),
                use_container_width=True
            )

            download_table(
                data,
                "kraken_live_trades.csv"
            )

        kraken_monitor()

        st.caption(
            "The application periodically opens a "
            "WebSocket to collect new trade batches. "
            "It does not capture every exchange trade."
        )

        st.warning(
            "Cryptocurrency prices are in USD. "
            "NSE-calibrated VaR and volatility parameters "
            "are not applied to this live feed."
        )


# ==========================================
# PAGE 3: PORTFOLIO ANALYTICS
# ==========================================

elif page == "Portfolio Analytics":

    st.title("Portfolio Risk Analytics")

    capital = st.number_input(
        "Investment capital (INR)",
        min_value=1000,
        value=100000,
        step=10000
    )

    confidence = st.selectbox(
        "VaR confidence level",
        [0.95, 0.99],
        format_func=lambda x: f"{x:.0%}"
    )

    st.subheader("Asset allocation")

    allocation = []

    columns = st.columns(4)

    for col, asset in zip(columns, ASSETS):

        value = col.slider(
            NAMES[asset],
            0,
            100,
            25,
            key=f"weight_{asset}"
        )

        allocation.append(value)

    weights = np.asarray(
        allocation,
        dtype=float
    )

    if weights.sum() == 0:

        st.error(
            "Allocate a positive weight to at least one asset."
        )

        st.stop()

    weights = weights / weights.sum()

    st.caption(
        "Entered allocations are normalized to sum to 100%."
    )

    estimation = returns[ASSETS].tail(252)

    covariance = estimation.cov().values * 252

    expected_returns = (
        estimation.mean().values * 252
    )

    expected, volatility, sharpe = portfolio_metrics(
        weights,
        expected_returns,
        covariance,
        risk_free_rate=0.06
    )

    portfolio_r = estimation.values @ weights

    var, es = historical_var_es(
        portfolio_r,
        confidence
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Estimated annual return",
        f"{expected*100:.2f}%"
    )

    b.metric(
        "Annual volatility",
        f"{volatility*100:.2f}%"
    )

    c.metric(
        "Historical daily VaR",
        money(var*capital)
    )

    d.metric(
        "Historical daily ES",
        money(es*capital)
    )

    st.caption(
        f"Estimated Sharpe ratio: {sharpe:.3f}. "
        "Assumed annual risk-free rate: 6%."
    )

    a, b = st.columns(2)

    with a:

        show_chart(
            px.pie(
                names=[NAMES[x] for x in ASSETS],
                values=weights,
                hole=0.55,
                title="Portfolio Allocation"
            )
        )

    with b:

        component, percentage = risk_contributions(
            weights,
            covariance
        )

        contribution = pd.DataFrame({
            "Asset": [NAMES[x] for x in ASSETS],
            "Capital Weight (%)": weights*100,
            "Risk Contribution (%)": percentage
        })

        show_chart(
            px.bar(
                contribution,
                x="Asset",
                y=[
                    "Capital Weight (%)",
                    "Risk Contribution (%)"
                ],
                barmode="group",
                title="Capital vs Risk Contribution"
            )
        )

    st.subheader("Daily risk model comparison")

    p_var, p_es = parametric_var_es(
        portfolio_r,
        confidence
    )

    mc_var, mc_es, _ = monte_carlo_var_es(
        portfolio_r,
        confidence,
        simulations=100000,
        seed=42
    )

    risk_table = pd.DataFrame({
        "Model": [
            "Historical",
            "Parametric",
            "Monte Carlo"
        ],
        "VaR_INR": [
            var*capital,
            p_var*capital,
            mc_var*capital
        ],
        "ES_INR": [
            es*capital,
            p_es*capital,
            mc_es*capital
        ]
    })

    st.dataframe(
        risk_table.round(2),
        use_container_width=True
    )

    download_table(
        risk_table,
        "custom_portfolio_risk.csv"
    )

    st.subheader("Asset correlation matrix")

    show_chart(
        px.imshow(
            estimation.corr(),
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            title="Historical Asset Correlations"
        )
    )

    st.subheader("Portfolio efficient frontier")

    frontier = load_csv(
        "results/efficient_frontier.csv"
    )

    fig = px.line(
        frontier,
        x="Volatility_%",
        y="Return_%",
        title="Minimum-Variance Efficient Frontier"
    )

    fig.add_scatter(
        x=[volatility*100],
        y=[expected*100],
        mode="markers",
        marker=dict(size=14, color="orange"),
        name="Custom Portfolio"
    )

    show_chart(fig)

    st.subheader("Optimised portfolio weights")

    st.dataframe(
        load_csv(
            "results/optimised_portfolio_weights.csv",
            True
        ).round(4),
        use_container_width=True
    )

    st.subheader("Out-of-sample portfolio performance")

    st.dataframe(
        load_csv(
            "results/out_of_sample_portfolio_performance.csv"
        ).round(4),
        use_container_width=True
    )

    st.caption(
        "Historical estimates are not guaranteed "
        "future returns. Transaction costs are excluded."
    )


# ==========================================
# PAGE 4: STATISTICAL BACKTESTING
# ==========================================

elif page == "Statistical Backtesting":

    st.title("Financial Risk Backtesting")

    predictions = load_csv(
        "results/var_backtest_predictions.csv"
    )

    predictions["Date"] = pd.to_datetime(
        predictions["Date"]
    )

    summary = load_csv(
        "results/kupiec_backtest_summary.csv"
    )

    a, b, c = st.columns(3)

    asset = a.selectbox(
        "Instrument",
        ALL_ASSETS,
        format_func=lambda x: NAMES[x]
    )

    model = b.selectbox(
        "Risk model",
        [
            "Historical",
            "Parametric",
            "Monte Carlo",
            "Dynamic GARCH"
        ]
    )

    confidence = c.selectbox(
        "Confidence",
        [0.95, 0.99],
        format_func=lambda x: f"{x:.0%}"
    )

    data = predictions[
        (predictions["Asset"] == asset)
        & (predictions["Model"] == model)
        & np.isclose(
            predictions["Confidence"],
            confidence
        )
    ].sort_values("Date")

    if data.empty:

        st.error("No matching backtesting observations.")
        st.stop()

    breaches = data[data["Breach"] == 1]

    result = kupiec_test(
        len(breaches),
        len(data),
        confidence
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Testing observations",
        len(data)
    )

    b.metric(
        "Expected breaches",
        f"{result['Expected_Breaches']:.2f}"
    )

    c.metric(
        "Actual breaches",
        len(breaches)
    )

    d.metric(
        "Kupiec p-value",
        f"{result['P_Value']:.4f}"
    )

    if result["P_Value"] >= 0.05:

        st.success(
            "Fail to reject H0: "
            "No significant evidence of incorrect "
            "unconditional breach frequency."
        )

    else:

        st.warning(
            "Reject H0: Observed breach frequency "
            "differs significantly from the expected rate."
        )

    fig = go.Figure()

    fig.add_scatter(
        x=data["Date"],
        y=data["Actual_Loss"]*100,
        name="Actual Loss",
        mode="lines"
    )

    fig.add_scatter(
        x=data["Date"],
        y=data["Predicted_VaR"]*100,
        name="Predicted VaR",
        mode="lines"
    )

    fig.add_scatter(
        x=breaches["Date"],
        y=breaches["Actual_Loss"]*100,
        name="VaR Breach",
        mode="markers",
        marker=dict(color="red", size=8)
    )

    fig.update_layout(
        title="Out-of-Sample VaR Breach Analysis",
        yaxis_title="Daily Loss (%)"
    )

    show_chart(fig)

    st.subheader("Statistical test results")

    st.dataframe(
        pd.DataFrame([result]).round(6),
        use_container_width=True
    )

    st.subheader("Compare all risk models")

    comparison = summary[
        np.isclose(
            summary["Confidence"],
            confidence
        )
    ]

    show_chart(
        px.bar(
            comparison,
            x="Asset",
            y="Quantile_Loss",
            color="Model",
            barmode="group",
            title="Quantile Loss — Lower is Better"
        )
    )

    st.dataframe(
        comparison.round(6),
        use_container_width=True
    )

    download_table(
        comparison,
        "backtesting_results.csv"
    )

    st.subheader("Equal-weight portfolio backtesting")

    st.dataframe(
        load_csv(
            "results/portfolio_backtest_summary.csv"
        ).round(6),
        use_container_width=True
    )

    st.caption(
        "Kupiec tests unconditional coverage, "
        "not independence of breaches. "
        "Failure to reject H0 is not proof of model validity."
    )


# ==========================================
# PAGE 5: STRESS TESTING
# ==========================================

elif page == "Stress Testing":

    st.title("Financial Stress Testing")

    historical = load_csv(
        "results/historical_stress_results.csv"
    )

    st.subheader("Historical crisis analysis")

    event = st.selectbox(
        "Historical event",
        historical["Event"].unique()
    )

    selected = historical[
        historical["Event"] == event
    ]

    show_chart(
        px.bar(
            selected,
            x="Asset",
            y="Maximum_Drawdown_%",
            color="Asset",
            title=f"Maximum Drawdown — {event}"
        )
    )

    st.dataframe(
        selected.round(4),
        use_container_width=True
    )

    st.subheader("Custom portfolio stress simulator")

    capital = st.number_input(
        "Initial portfolio value (INR)",
        min_value=1000,
        value=100000,
        step=10000
    )

    weights_table = load_csv(
        "results/optimised_portfolio_weights.csv",
        True
    ).loc[ASSETS]

    strategy = st.selectbox(
        "Portfolio strategy",
        weights_table.columns
    )

    weights = weights_table[strategy].values

    scenario_matrix = load_csv(
        "results/sector_shock_matrix.csv",
        True
    )

    scenario = st.selectbox(
        "Stress scenario",
        ["Custom Shock"] + list(
            scenario_matrix.index
        )
    )

    if scenario == "Custom Shock":

        shocks = []

        columns = st.columns(4)

        for col, asset in zip(columns, ASSETS):

            shock = col.slider(
                NAMES[asset],
                -100,
                50,
                -20,
                key=f"shock_{asset}"
            )

            shocks.append(shock/100)

    else:

        shocks = scenario_matrix.loc[
            scenario,
            ASSETS
        ].values

    result = apply_stress(
        weights,
        shocks,
        capital
    )

    a, b, c = st.columns(3)

    a.metric(
        "Portfolio return",
        f"{result['Portfolio_Return_%']:.2f}%"
    )

    b.metric(
        "Financial loss",
        money(result["Loss_INR"])
    )

    c.metric(
        "Remaining capital",
        money(result["Remaining_Capital_INR"])
    )

    contribution = pd.DataFrame({
        "Asset": [NAMES[x] for x in ASSETS],
        "Weight_%": weights*100,
        "Shock_%": np.asarray(shocks)*100,
        "Profit_Loss_INR":
            weights*np.asarray(shocks)*capital
    })

    show_chart(
        px.bar(
            contribution,
            x="Asset",
            y="Profit_Loss_INR",
            color="Asset",
            title="Asset-Level Stress Impact"
        )
    )

    st.dataframe(
        contribution.round(2),
        use_container_width=True
    )

    download_table(
        contribution,
        "custom_stress_results.csv"
    )

    st.subheader("Volatility and correlation stress")

    covariance_stress = load_csv(
        "results/covariance_stress_results.csv"
    )

    confidence = st.selectbox(
        "Stress risk confidence",
        [0.95, 0.99],
        format_func=lambda x: f"{x:.0%}"
    )

    selected_stress = covariance_stress[
        np.isclose(
            covariance_stress["Confidence"],
            confidence
        )
    ].copy()

    # Stored experiments use an equal-weight
    # portfolio with initial capital of INR 100000.

    selected_stress["Stressed_VaR_INR"] *= (
        capital/100000
    )

    selected_stress["Stressed_ES_INR"] *= (
        capital/100000
    )

    st.caption(
        "Covariance stress experiments use the "
        "equal-weight reference portfolio, independently "
        "of the custom strategy selected above."
    )

    show_chart(
        px.bar(
            selected_stress,
            x="Scenario",
            y=[
                "Stressed_VaR_INR",
                "Stressed_ES_INR"
            ],
            barmode="group",
            title="Stressed VaR and Expected Shortfall"
        )
    )

    st.subheader("Optimised portfolio stress comparison")

    st.dataframe(
        load_csv(
            "results/optimised_portfolio_stress.csv"
        ).round(4),
        use_container_width=True
    )

    st.caption(
        "Hypothetical shocks are sensitivity experiments, "
        "not forecasts or estimated event probabilities."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "QuantRisk | BS-MS Mathematics and Data Science | "
    "Academic Research Project | HBTU Kanpur"
)
