# app.py
import streamlit as st
import plotly.graph_objects as go
from stock_data import StockDataFetcher
from preprocessor import StockPreprocessor

st.set_page_config(page_title="Fin-Adivisor", layout="wide")
st.title("📈 Fin-Adivisor: Stock Analysis & Prediction")

# Sidebar
st.sidebar.header("Settings")
tickers_input = st.sidebar.text_input("Enter tickers (comma-separated)", "AAPL,MSFT,XOM")
tickers = [t.strip().upper() for t in tickers_input.split(",")]
lookback_days = st.sidebar.number_input("Lookback Days for Prediction", min_value=5, max_value=100, value=30)
run_button = st.sidebar.button("Run Analysis")

# ----------------- Plot functions -----------------
def plot_price_ma(df, ticker):
    ticker_df = df[df['Ticker'] == ticker]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ticker_df['Date'], y=ticker_df['Close'], mode='lines', name='Close'))
    fig.add_trace(go.Scatter(x=ticker_df['Date'], y=ticker_df['MA_7'], mode='lines', name='MA_7'))
    fig.add_trace(go.Scatter(x=ticker_df['Date'], y=ticker_df['MA_30'], mode='lines', name='MA_30'))
    fig.update_layout(title=f"{ticker} Price with Moving Averages", xaxis_title="Date", yaxis_title="Price")
    return fig

def plot_rsi(df, ticker):
    ticker_df = df[df['Ticker'] == ticker]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ticker_df['Date'], y=ticker_df['RSI'], mode='lines', name='RSI'))
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
    fig.update_layout(title=f"{ticker} RSI", xaxis_title="Date", yaxis_title="RSI")
    return fig

def plot_volatility(df, ticker):
    ticker_df = df[df['Ticker'] == ticker]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ticker_df['Date'], y=ticker_df['Volatility'], mode='lines', name='Volatility'))
    fig.update_layout(title=f"{ticker} Volatility (30-day)", xaxis_title="Date", yaxis_title="Volatility")
    return fig

def plot_clusters(cluster_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cluster_df['Volatility'],
        y=cluster_df['Avg_Return'],
        text=cluster_df['Ticker'],
        mode='markers+text',
        textposition='top center'
    ))
    fig.update_layout(title="Stocks Clustering: Avg_Return vs Volatility",
                      xaxis_title="Volatility",
                      yaxis_title="Avg Return")
    return fig

# ----------------- Decision Function -----------------
def generate_decision(df, ticker):
    """Generate simple Buy/Sell/HOLD decision based on MA crossover and RSI"""
    ticker_df = df[df['Ticker'] == ticker].copy()
    last = ticker_df.iloc[-1]

    # MA decision
    if last['MA_7'] > last['MA_30']:
        decision_ma = "BUY"
    elif last['MA_7'] < last['MA_30']:
        decision_ma = "SELL"
    else:
        decision_ma = "HOLD"

    # RSI decision
    if last['RSI'] < 30:
        decision_rsi = "BUY"
    elif last['RSI'] > 70:
        decision_rsi = "SELL"
    else:
        decision_rsi = "HOLD"

    # Combine
    if decision_ma == decision_rsi:
        return decision_ma
    elif decision_ma != "HOLD":
        return decision_ma
    elif decision_rsi != "HOLD":
        return decision_rsi
    else:
        return "HOLD"

# ----------------- Run Analysis -----------------
if run_button:
    with st.spinner("Fetching and processing stock data..."):
        # Step 1: Fetch data
        fetcher = StockDataFetcher()
        raw_data = fetcher.fetch_multiple_stocks(tickers)

        if raw_data is not None:
            # Step 2: Preprocess (technical indicators)
            preprocessor = StockPreprocessor()
            processed_data = preprocessor.add_technical_indicators(raw_data)

            # Step 3: Prepare prediction data (first ticker)
            first_ticker = tickers[0]
            X, y = preprocessor.prepare_for_prediction(processed_data, first_ticker, lookback=lookback_days)

            # Step 4: Clustering features
            cluster_features = preprocessor.get_clustering_features(processed_data)

            # Step 5: Dynamic decision
            decision = generate_decision(processed_data, first_ticker)

            result = {
                'raw_data': raw_data,
                'processed_data': processed_data,
                'X': X,
                'y': y,
                'cluster_features': cluster_features,
                'decision': decision
            }

            st.success("✅ Analysis Complete!")

            # ---- Tabs ----
            tabs = st.tabs(["Raw Data", "Technical Indicators", "Prediction Sample", "Clustering Features", "Decision"])

            # Tab 1: Raw Data
            with tabs[0]:
                st.subheader("Raw Stock Data")
                st.dataframe(result['raw_data'])

            # Tab 2: Technical Indicators + Plots
            with tabs[1]:
                st.subheader("Processed Data with Technical Indicators")
                st.dataframe(result['processed_data'])

                st.subheader("Price + Moving Averages")
                st.plotly_chart(plot_price_ma(result['processed_data'], first_ticker))

                st.subheader("RSI")
                st.plotly_chart(plot_rsi(result['processed_data'], first_ticker))

                st.subheader("Volatility")
                st.plotly_chart(plot_volatility(result['processed_data'], first_ticker))

            # Tab 3: Prediction Sample
            with tabs[2]:
                st.subheader(f"Prediction Data for {first_ticker}")
                st.write(f"X shape: {result['X'].shape}, y shape: {result['y'].shape}")
                st.write("First sample X (first 5 days of features):")
                st.write(result['X'][0][:5])
                st.write(f"First sample y: {result['y'][0]}")

            # Tab 4: Clustering Features + Plot
            with tabs[3]:
                st.subheader("Clustering Features")
                st.dataframe(result['cluster_features'])
                st.subheader("Cluster Plot")
                st.plotly_chart(plot_clusters(result['cluster_features']))

            # Tab 5: Dynamic Decision
            with tabs[4]:
                st.subheader("Dynamic Buy/Sell/HOLD Signal")
                st.info(result["decision"])

        else:
            st.error("❌ Failed to fetch stock data. Check ticker symbols or internet connection.")
