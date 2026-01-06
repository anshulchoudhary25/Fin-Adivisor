# service.py
import pandas as pd
from stock_data import StockDataFetcher
from preprocessor import StockPreprocessor

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "TSLA", "XOM", "CVX", "JPM", "BAC", "JNJ", "PFE"]

def run_full_analysis(tickers=None):
    if tickers is None:
        tickers = DEFAULT_TICKERS

    # Step 1: Fetch stock data
    fetcher = StockDataFetcher()
    raw_data = fetcher.fetch_multiple_stocks(tickers)
    if raw_data is None:
        print("No stock data available. Exiting.")
        return None

    print("\n--- Step 1: Raw Data ---")
    print(raw_data.groupby('Ticker')['Close'].count())

    # Step 2: Preprocess data (add technical indicators)
    preprocessor = StockPreprocessor()
    processed_data = preprocessor.add_technical_indicators(raw_data)

    print("\n--- Step 2: Processed Data ---")
    print(processed_data[['Ticker', 'Date', 'Close', 'MA_7', 'MA_30', 'RSI', 'Volatility']].head())

    # Step 3: Prepare data for prediction (example for first ticker)
    first_ticker = tickers[0]
    X, y = preprocessor.prepare_for_prediction(processed_data, first_ticker)
    print(f"\n--- Step 3: Prediction Data for {first_ticker} ---")
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    # Step 4: Prepare clustering features
    cluster_features = preprocessor.get_clustering_features(processed_data)
    print("\n--- Step 4: Clustering Features ---")
    print(cluster_features)

    # Return all results in a dict
    return {
        'raw_data': raw_data,
        'processed_data': processed_data,
        'X': X,
        'y': y,
        'cluster_features': cluster_features
    }


# Test service
if __name__ == "__main__":
    results = run_full_analysis(DEFAULT_TICKERS)
