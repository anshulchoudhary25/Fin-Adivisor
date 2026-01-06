"""
Data Preprocessing Module
Unit III: Feature Engineering and Data Preparation
"""

import pandas as pd
import numpy as np

class StockPreprocessor:
    """Preprocesses stock data and creates features"""
    
    def __init__(self):
        pass
    
    def add_technical_indicators(self, df):
        """
        Add technical indicators to stock data
        
        Args:
            df (DataFrame): Stock data with Close, Volume columns
        
        Returns:
            DataFrame: Data with added indicators
        """
        df = df.copy()
        df = df.sort_values(by='Date')

        
        # Group by ticker to calculate indicators per stock
        result_dfs = []
        
        for ticker in df['Ticker'].unique():
            ticker_df = df[df['Ticker'] == ticker].copy()
            
            # 1. Moving Averages
            ticker_df['MA_7'] = ticker_df['Close'].rolling(window=7, min_periods=1).mean()
            ticker_df['MA_30'] = ticker_df['Close'].rolling(window=30, min_periods=1).mean()
            
            # 2. Daily Returns (percentage change)
            ticker_df['Daily_Return'] = ticker_df['Close'].pct_change()
            
            # 3. Volatility (standard deviation of returns over 30 days)
            ticker_df['Volatility'] = ticker_df['Daily_Return'].rolling(window=30, min_periods=1).std()
            
            # 4. RSI (Relative Strength Index)
            ticker_df['RSI'] = self.calculate_rsi(ticker_df['Close'])
            
            # 5. Volume Change
            ticker_df['Volume_Change'] = ticker_df['Volume'].pct_change()
            
            # 6. Price Momentum (7-day)
            ticker_df['Momentum_7'] = ticker_df['Close'] - ticker_df['Close'].shift(7)
            
            result_dfs.append(ticker_df)
        
        # Combine all tickers back together
        result_df = pd.concat(result_dfs, ignore_index=True)
        
        # Fill NaN values
        result_df.fillna(method='bfill', inplace=True)
        result_df.fillna(0, inplace=True)
        
        print(f"✓ Added technical indicators")
        print(f"✓ New columns: {list(result_df.columns)}")
        
        return result_df
    
    def calculate_rsi(self, prices, period=14):
        """
        Calculate Relative Strength Index
        
        Args:
            prices (Series): Price data
            period (int): RSI period (default 14)
        
        Returns:
            Series: RSI values
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def prepare_for_prediction(self, df, ticker, lookback=30):
        """
        Prepare data for ML prediction
        Creates sequences for time series prediction
        
        Args:
            df (DataFrame): Preprocessed stock data
            ticker (str): Stock ticker to prepare
            lookback (int): Number of past days to use
        
        Returns:
            X (array): Feature sequences
            y (array): Target values (next day close price)
        """
        ticker_df = df[df['Ticker'] == ticker].sort_values('Date').copy()
        
        # Select features
        feature_cols = ['Close', 'Volume', 'MA_7', 'MA_30', 'Daily_Return', 
                       'Volatility', 'RSI', 'Momentum_7']
        
        data = ticker_df[feature_cols].values
        
        X, y = [], []
        
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])  # Past 'lookback' days
            y.append(data[i, 0])  # Next day's closing price (index 0 is Close)
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"✓ Prepared {len(X)} samples for {ticker}")
        print(f"  X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y
    
    def get_clustering_features(self, df):
        """
        Prepare features for clustering stocks
        
        Args:
            df (DataFrame): Preprocessed data
        
        Returns:
            DataFrame: Aggregated features per stock
        """
        features = []
        
        for ticker in df['Ticker'].unique():
            ticker_df = df[df['Ticker'] == ticker]
            
            feature_dict = {
                'Ticker': ticker,
                'Sector': ticker_df['Sector'].iloc[0],
                'Avg_Return': ticker_df['Daily_Return'].mean(),
                'Volatility': ticker_df['Volatility'].mean(),
                'Avg_Volume': ticker_df['Volume'].mean(),
                'Price_Range': ticker_df['Close'].max() - ticker_df['Close'].min(),
                'Avg_RSI': ticker_df['RSI'].mean()
            }
            
            features.append(feature_dict)
        
        feature_df = pd.DataFrame(features)
        print(f"✓ Prepared clustering features for {len(feature_df)} stocks")
        
        return feature_df
    
    def preprocess_universe(self, universe):
        """
        Preprocess a dictionary of stock DataFrames
        
        Args:
            universe (dict): {'AAPL': df1, 'MSFT': df2, ...}
            
        Returns:
            dict: preprocessed stock data
        """
        processed = {}
        for ticker, df in universe.items():
            # Add technical indicators
            processed[ticker] = self.add_technical_indicators(df)
        
        print(f"✓ Preprocessed {len(processed)} stocks in universe")
        return processed



# Test the module
if __name__ == "__main__":
    from stock_data import StockDataFetcher
    
    print("="*60)
    print("TESTING PREPROCESSOR")
    print("="*60)
    
    # Fetch data
    fetcher = StockDataFetcher()
    raw_data = fetcher.fetch_multiple_stocks(['AAPL', 'MSFT', 'XOM'])
    
    if raw_data is not None:
        # Preprocess
        preprocessor = StockPreprocessor()
        
        print("\n--- Adding Technical Indicators ---")
        processed_data = preprocessor.add_technical_indicators(raw_data)
        print(processed_data[['Ticker', 'Date', 'Close', 'MA_7', 'RSI', 'Volatility']].head(10))
        
        print("\n--- Preparing for Prediction ---")
        X, y = preprocessor.prepare_for_prediction(processed_data, 'AAPL')
        print(f"Sample X[0]: {X[0][:5]}")  # First 5 days of first sample
        print(f"Sample y[0]: {y[0]}")
        
        print("\n--- Clustering Features ---")
        cluster_features = preprocessor.get_clustering_features(processed_data)
        print(cluster_features)