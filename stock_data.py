"""
Data Collection Module - Fetches stock data from Yahoo Finance
Unit III: Data Processing
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

class StockDataFetcher:
    """Fetches and manages stock market data"""
    
    def __init__(self):
        # Define stock universe with sectors
        self.stock_info = {
            'AAPL': {'name': 'Apple', 'sector': 'Tech'},
            'MSFT': {'name': 'Microsoft', 'sector': 'Tech'},
            'GOOGL': {'name': 'Google', 'sector': 'Tech'},
            'TSLA': {'name': 'Tesla', 'sector': 'Auto'},
            'XOM': {'name': 'Exxon', 'sector': 'Oil'},
            'CVX': {'name': 'Chevron', 'sector': 'Oil'},
            'JPM': {'name': 'JP Morgan', 'sector': 'Finance'},
            'BAC': {'name': 'Bank of America', 'sector': 'Finance'},
            'JNJ': {'name': 'Johnson & Johnson', 'sector': 'Healthcare'},
            'PFE': {'name': 'Pfizer', 'sector': 'Healthcare'}
        }
    
    def fetch_single_stock(self, ticker, period='2y'):
        """
        Fetch data for a single stock
        
        Args:
            ticker (str): Stock ticker symbol
            period (str): Time period (1y, 2y, 5y, etc.)
        
        Returns:
            DataFrame: Stock data with OHLCV
        """
        try:
            print(f"Fetching data for {ticker}...")
            stock = yf.Ticker(ticker)
            df = stock.history(period=period)
            
            if df.empty:
                print(f"No data found for {ticker}")
                return None
            
            # Add ticker and sector information
            df['Ticker'] = ticker
            df['Sector'] = self.stock_info.get(ticker, {}).get('sector', 'Unknown')
            
            # Reset index to make Date a column
            df.reset_index(inplace=True)
            
            print(f"✓ Fetched {len(df)} records for {ticker}")
            return df
            
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            return None
    
    def fetch_multiple_stocks(self, ticker_list=None):
        """
        Fetch data for multiple stocks
        
        Args:
            ticker_list (list): List of tickers. If None, fetches all.
        
        Returns:
            DataFrame: Combined data for all stocks
        """
        if ticker_list is None:
            ticker_list = list(self.stock_info.keys())
        
        all_data = []
        
        for ticker in ticker_list:
            df = self.fetch_single_stock(ticker)
            if df is not None:
                all_data.append(df)
        
        if not all_data:
            print("No data fetched!")
            return None
        
        # Combine all dataframes
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\n✓ Total records: {len(combined_df)}")
        print(f"✓ Date range: {combined_df['Date'].min()} to {combined_df['Date'].max()}")
        
        return combined_df
    
    def get_stock_info(self, ticker):
        """Get sector and name information for a stock"""
        return self.stock_info.get(ticker, {'name': 'Unknown', 'sector': 'Unknown'})
    
    def get_latest_price(self, ticker):
        """Get the most recent closing price"""
        try:
            stock = yf.Ticker(ticker)
            data = stock.history(period='1d')
            if not data.empty:
                return data['Close'].iloc[-1]
            return None
        except:
            return None


# Test the module
if __name__ == "__main__":
    print("="*60)
    print("TESTING STOCK DATA FETCHER")
    print("="*60)
    
    fetcher = StockDataFetcher()
    
    # Test 1: Fetch single stock
    print("\n--- Test 1: Single Stock ---")
    aapl_data = fetcher.fetch_single_stock('AAPL', period='1y')
    if aapl_data is not None:
        print(aapl_data.head())
    
    # Test 2: Fetch multiple stocks
    print("\n--- Test 2: Multiple Stocks ---")
    all_stocks = fetcher.fetch_multiple_stocks(['AAPL', 'MSFT', 'XOM'])
    if all_stocks is not None:
        print(all_stocks.groupby('Ticker')['Close'].count())
    
    # Test 3: Get latest price
    print("\n--- Test 3: Latest Price ---")
    latest = fetcher.get_latest_price('AAPL')
    print(f"AAPL Latest Price: ${latest:.2f}")