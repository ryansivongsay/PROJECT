```python
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Stock Analysis & Portfolio Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Analysis and Portfolio Performance Dashboard")
st.write(
    "Analyze individual stocks, evaluate portfolio performance, "
    "and compare results against the S&P 500 benchmark (SPY)."
)

st.caption(
    "Educational analysis using historical market data. "
    "Prices and indicators are not guaranteed to be real-time."
)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

@st.cache_data(ttl=900)
def get_stock_data(ticker, period):
    """Download adjusted historical stock prices."""
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.Series(dtype=float)

    # Handle both regular and MultiIndex yfinance columns
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            return pd.Series(dtype=float)
    else:
        if "Close" not in data.columns:
            return pd.Series(dtype=float)
        close = data["Close"]

    return close.dropna().astype(float)


def calculate_rsi(prices, period=14):
    """Calculate RSI using rolling average gains and losses."""
    changes = prices.diff()

    gains = changes.clip(lower=0)
    losses = -changes.clip(upper=0)

    average_gain = gains.rolling(period).mean()
    average_loss = losses.rolling(period).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + relative_strength))

    # Handle periods with gains but no losses
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)

    return rsi


def calculate_stock_metrics(prices):
    """Calculate the required individual stock indicators."""
    prices = prices.dropna()

    if len(prices) < 50:
        raise ValueError("At least 50 trading days of data are needed.")

    current_price = prices.iloc[-1]

    ma20 = prices.rolling(20).mean()
    ma50 = prices.rolling(50).mean()

    current_ma20 = ma20.iloc[-1]
    current_ma50 = ma50.iloc[-1]

    if current_price > current_ma20 > current_ma50:
        trend = "Strong Uptrend"
    elif current_price < current_ma20 < current_ma50:
        trend = "Strong Downtrend"
    else:
        trend = "Mixed"

    rsi_series = calculate_rsi(prices)
    current_rsi = rsi_series.iloc[-1]

    if pd.isna(current_rsi):
        rsi_status = "Unavailable"
    elif current_rsi > 70:
        rsi_status = "Overbought"
    elif current_rsi < 30:
        rsi_status = "Oversold"
    else:
        rsi_status = "Neutral"

    daily_returns = prices.pct_change()
    volatility_series = daily_returns.rolling(20).std() * np.sqrt(252)
    annualized_volatility = volatility_series.iloc[-1]

    if pd.isna(annualized_volatility):
        volatility_level = "Unavailable"
    elif annualized_volatility > 0.40:
        volatility_level = "High"
    elif annualized_volatility > 0.25:
        volatility_level = "Medium"
    else:
        volatility_level = "Low"

    # Educational recommendation rule from the assignment
    if trend == "Strong Uptrend" and rsi_status == "Neutral":
        recommendation = "Buy"
    elif trend == "Strong Downtrend" and rsi_status == "Neutral":
        recommendation = "Sell"
    else:
        recommendation = "Hold"

    return {
        "Current Price": current_price,
        "20-Day Moving Average": current_ma20,
        "50-Day Moving Average": current_ma50,
        "Trend": trend,
        "RSI": current_rsi,
        "RSI Status": rsi_status,
        "Annualized Volatility": annualized_volatility,
        "Volatility Level": volatility_level,
        "Recommendation": recommendation,
        "MA20 Series": ma20,
        "MA50 Series": ma50,
        "RSI Series": rsi_series,
    }


def calculate_portfolio(prices, weights, risk_free_rate=0.0):
    """Calculate portfolio and benchmark performance metrics."""
    daily_returns = prices.pct_change().dropna()

    portfolio_returns = daily_returns[weights.index].dot(weights)
    benchmark_returns = daily_returns["SPY"]

    portfolio_total_return = (1 + portfolio_returns).prod() - 1
    benchmark_total_return = (1 + benchmark_returns).prod() - 1

    portfolio_volatility = portfolio_returns.std() * np.sqrt(252)
    benchmark_volatility = benchmark_returns.std() * np.sqrt(252)

    daily_risk_free_rate = risk_free_rate / 252

    if portfolio_returns.std() != 0:
        portfolio_sharpe = (
            (portfolio_returns.mean() - daily_risk_free_rate)
            / portfolio_returns.std()
        ) * np.sqrt(252)
    else:
        portfolio_sharpe = np.nan

    if benchmark_returns.std() != 0:
        benchmark_sharpe = (
            (benchmark_returns.mean() - daily_risk_free_rate)
            / benchmark_returns.std()
        ) * np.sqrt(252)
    else:
        benchmark_sharpe = np.nan

    performance_difference = (
        portfolio_total_return - benchmark_total_return
    )

    portfolio_growth = (1 + portfolio_returns).cumprod()
    benchmark_growth = (1 + benchmark_returns).cumprod()

    growth_data = pd.DataFrame({
        "Portfolio": portfolio_growth,
        "SPY Benchmark": benchmark_growth
    })

    metrics = {
        "Portfolio Total Return": portfolio_total_return,
        "SPY Total Return": benchmark_total_return,
        "Outperformance": performance_difference,
        "Portfolio Annualized Volatility": portfolio_volatility,
        "SPY Annualized Volatility": benchmark_volatility,
        "Portfolio Sharpe Ratio": portfolio_sharpe,
        "SPY Sharpe Ratio": benchmark_sharpe,
    }

    return metrics, growth_data, portfolio_returns, benchmark_returns


# --------------------------------------------------
# SIDEBAR INPUTS
# --------------------------------------------------

st.sidebar.header("Dashboard Settings")

stock_ticker = st.sidebar.text_input(
    "Individual stock ticker",
    value="AAPL"
).strip().upper()

st.sidebar.caption("Examples: AAPL, MSFT, NVDA, AMZN, GOOGL")

st.sidebar.divider()

st.sidebar.subheader("Portfolio Settings")

default_tickers = "AAPL,MSFT,AMZN,GOOGL,NVDA"

ticker_input = st.sidebar.text_input(
    "Enter five portfolio tickers",
    value=default_tickers
)

weight_input = st.sidebar.text_input(
    "Enter five weights (comma-separated)",
    value="0.20,0.20,0.20,0.20,0.20"
)

risk_free_rate = st.sidebar.number_input(
    "Annual risk-free rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=0.0,
    step=0.25
) / 100

# --------------------------------------------------
# VALIDATE PORTFOLIO INPUTS
# --------------------------------------------------

try:
    portfolio_tickers = [
        ticker.strip().upper()
        for ticker in ticker_input.split(",")
        if ticker.strip()
    ]

    weight_values = [
        float(weight.strip())
        for weight in weight_input.split(",")
    ]

    if len(portfolio_tickers) != 5:
        raise ValueError("Enter exactly five stock tickers.")

    if len(weight_values) != 5:
        raise ValueError("Enter exactly five portfolio weights.")

    if len(set(portfolio_tickers)) != 5:
        raise ValueError("Each portfolio ticker must be unique.")

    if "SPY" in portfolio_tickers:
        raise ValueError("Use SPY as the benchmark, not as a portfolio stock.")

    if any(weight < 0 for weight in weight_values):
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(sum(weight_values), 1.0, atol=0.001):
        raise ValueError("Portfolio weights must add up to 1.00 (100%).")

    weights = pd.Series(weight_values, index=portfolio_tickers)

    valid_portfolio_inputs = True

except ValueError as error:
    st.sidebar.error(str(error))
    valid_portfolio_inputs = False


# --------------------------------------------------
# PART 1: INDIVIDUAL STOCK ANALYSIS
# --------------------------------------------------

st.header("Part 1: Individual Stock Analysis")

if st.button("Run Individual Stock Analysis", type="primary"):
    if not stock_ticker:
        st.error("Please enter a stock ticker.")
    else:
        with st.spinner(f"Downloading {stock_ticker} data..."):
            try:
                stock_prices = get_stock_data(stock_ticker, "6mo")

                if stock_prices.empty:
                    st.error("No data found. Check the ticker symbol.")
                else:
                    stock_metrics = calculate_stock_metrics(stock_prices)

                    st.subheader(f"{stock_ticker} Analysis")

                    price_col, trend_col, rsi_col, volatility_col = st.columns(4)

                    price_col.metric(
                        "Latest Closing Price",
                        f"${stock_metrics['Current Price']:.2f}"
                    )

                    trend_col.metric(
                        "Trend",
                        stock_metrics["Trend"]
                    )

                    rsi_value = stock_metrics["RSI"]
                    rsi_col.metric(
                        "14-Day RSI",
                        f"{rsi_value:.2f}" if pd.notna(rsi_value) else "N/A"
                    )

                    volatility_value = stock_metrics["Annualized Volatility"]
                    volatility_col.metric(
                        "Annualized Volatility",
                        f"{volatility_value:.2%}"
                        if pd.notna(volatility_value) else "N/A"
                    )

                    st.subheader("Stock Indicator Summary")

                    summary = pd.DataFrame({
                        "Indicator": [
                            "Latest Closing Price",
                            "20-Day Moving Average",
                            "50-Day Moving Average",
                            "Trend",
                            "RSI Status",
                            "Volatility Level",
                            "Recommendation"
                        ],
                        "Result": [
                            f"${stock_metrics['Current Price']:.2f}",
                            f"${stock_metrics['20-Day Moving Average']:.2f}",
                            f"${stock_metrics['50-Day Moving Average']:.2f}",
                            stock_metrics["Trend"],
                            stock_metrics["RSI Status"],
                            stock_metrics["Volatility Level"],
                            stock_metrics["Recommendation"]
                        ]
                    })

                    st.dataframe(summary, use_container_width=True, hide_index=True)

                    st.subheader("Stock Price and Moving Averages")

                    chart_data = pd.DataFrame({
                        "Closing Price": stock_prices,
                        "20-Day Moving Average": stock_metrics["MA20 Series"],
                        "50-Day Moving Average": stock_metrics["MA50 Series"]
                    })

                    st.line_chart(chart_data)

                    st.subheader("RSI Chart")
                    st.line_chart(stock_metrics["RSI Series"])

                    st.subheader("Analysis Interpretation")

                    st.write(
                        f"The latest available closing price for {stock_ticker} "
                        f"is ${stock_metrics['Current Price']:.2f}. "
                        f"The 20-day moving average is "
                        f"${stock_metrics['20-Day Moving Average']:.2f}, "
                        f"and the 50-day moving average is "
                        f"${stock_metrics['50-Day Moving Average']:.2f}."
                    )

                    st.write(
                        f"The stock is currently classified as "
                        f"**{stock_metrics['Trend']}** based on the relationship "
                        f"between its closing price and moving averages."
                    )

                    if pd.notna(rsi_value):
                        st.write(
                            f"The RSI is {rsi_value:.2f}, which indicates that "
                            f"the stock is **{stock_metrics['RSI Status'].lower()}**."
                        )

                    if pd.notna(volatility_value):
                        st.write(
                            f"Its 20-day annualized volatility is "
                            f"{volatility_value:.2%}, classified as "
                            f"**{stock_metrics['Volatility Level'].lower()}** risk "
                            f"under the project's thresholds."
                        )

                    st.write(
                        f"The rule-based recommendation is "
                        f"**{stock_metrics['Recommendation']}**. "
                        "This follows the simplified assignment rule combining "
                        "the trend and RSI classifications."
                    )

            except Exception as error:
                st.error(f"Could not complete stock analysis: {error}")


# --------------------------------------------------
# PART 2: PORTFOLIO PERFORMANCE
# --------------------------------------------------

st.divider()
st.header("Part 2: Portfolio Performance")

st.write(
    "Compare a five-stock portfolio with the SPY benchmark using "
    "one year of historical adjusted closing prices."
)

if st.button("Run Portfolio Analysis", type="primary"):
    if not valid_portfolio_inputs:
        st.error("Fix the portfolio settings in the sidebar before running.")
    else:
        with st.spinner("Downloading portfolio and benchmark data..."):
            try:
                all_tickers = portfolio_tickers + ["SPY"]
                price_series = {}

                for ticker in all_tickers:
                    series = get_stock_data(ticker, "1y")

                    if series.empty:
                        raise ValueError(
                            f"No historical data found for {ticker}."
                        )

                    price_series[ticker] = series

                prices = pd.concat(price_series, axis=1).dropna()

                if len(prices) < 30:
                    raise ValueError(
                        "Not enough overlapping historical data for analysis."
                    )

                metrics, growth_data, portfolio_returns, benchmark_returns = (
                    calculate_portfolio(
                        prices,
                        weights,
                        risk_free_rate
                    )
                )

                st.subheader("Portfolio Allocation")

                allocation = pd.DataFrame({
                    "Stock": weights.index,
                    "Weight": weights.values
                })

                allocation["Weight"] = allocation["Weight"].map(
                    lambda value: f"{value:.0%}"
                )

                st.dataframe(
                    allocation,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Portfolio vs. SPY Performance")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Portfolio Total Return",
                    f"{metrics['Portfolio Total Return']:.2%}"
                )

                col2.metric(
                    "SPY Total Return",
                    f"{metrics['SPY Total Return']:.2%}"
                )

                col3.metric(
                    "Outperformance vs. SPY",
                    f"{metrics['Outperformance']:+.2%}"
                )

                st.subheader("Risk and Return Metrics")

                comparison = pd.DataFrame({
                    "Metric": [
                        "Total Return",
                        "Annualized Volatility",
                        "Sharpe Ratio"
                    ],
                    "Portfolio": [
                        f"{metrics['Portfolio Total Return']:.2%}",
                        f"{metrics['Portfolio Annualized Volatility']:.2%}",
                        f"{metrics['Portfolio Sharpe Ratio']:.2f}"
                        if pd.notna(metrics["Portfolio Sharpe Ratio"]) else "N/A"
                    ],
                    "SPY Benchmark": [
                        f"{metrics['SPY Total Return']:.2%}",
                        f"{metrics['SPY Annualized Volatility']:.2%}",
                        f"{metrics['SPY Sharpe Ratio']:.2f}"
                        if pd.notna(metrics["SPY Sharpe Ratio"]) else "N/A"
                    ]
                })

                st.dataframe(
                    comparison,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Portfolio Growth vs. SPY")

                st.line_chart(growth_data)

                st.subheader("Portfolio Performance Interpretation")

                if metrics["Outperformance"] > 0:
                    st.write(
                        f"The portfolio outperformed SPY by "
                        f"{metrics['Outperformance']:.2%} over the "
                        "selected one-year period."
                    )
                elif metrics["Outperformance"] < 0:
                    st.write(
                        f"The portfolio underperformed SPY by "
                        f"{abs(metrics['Outperformance']):.2%} over the "
                        "selected one-year period."
                    )
                else:
                    st.write("The portfolio and SPY had equal total returns.")

                if (
                    metrics["Portfolio Annualized Volatility"]
                    > metrics["SPY Annualized Volatility"]
                ):
                    st.write(
                        "The portfolio had higher annualized volatility than "
                        "SPY, indicating greater historical return variability."
                    )
                else:
                    st.write(
                        "The portfolio had lower or equal annualized volatility "
                        "compared with SPY, indicating lower or similar "
                        "historical return variability."
                    )

                if (
                    pd.notna(metrics["Portfolio Sharpe Ratio"])
                    and pd.notna(metrics["SPY Sharpe Ratio"])
                ):
                    if (
                        metrics["Portfolio Sharpe Ratio"]
                        > metrics["SPY Sharpe Ratio"]
                    ):
                        st.write(
                            "The portfolio had a higher Sharpe ratio, meaning "
                            "it generated more historical excess return per "
                            "unit of risk under the selected risk-free rate."
                        )
                    else:
                        st.write(
                            "SPY had a higher or equal Sharpe ratio, meaning "
                            "the benchmark had better or equal historical "
                            "risk-adjusted performance."
                        )

                st.caption(
                    "Portfolio returns are calculated from daily weighted "
                    "stock returns, which assumes the portfolio is rebalanced "
                    "to the target weights each trading day. The Sharpe ratio "
                    "uses the risk-free rate entered in the sidebar."
                )

                # Allow the user to download the underlying price data
                csv_data = prices.to_csv().encode("utf-8")

                st.download_button(
                    label="Download Historical Price Data (CSV)",
                    data=csv_data,
                    file_name="portfolio_historical_prices.csv",
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Could not complete portfolio analysis: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Stock Analysis and Portfolio Performance Dashboard | "
    "Built with Python, Streamlit, Pandas, NumPy, and yfinance."
)

st.caption(
    "For educational purposes only. Historical performance and "
    "rule-based indicators do not guarantee future results."
)
```
