# agent/advisor_agent.py
"""
Advisor Agent that ties together:
- StockDataFetcher (stock_data.py)
- StockPreprocessor (preprocessor.py)
- ICAAnalyzer (ica_analysis.py)
- StockPredictor (predictor.py)
- StockClusterer (clustering.py)
- ResolutionEngine (resolution.py)

This agent:
1. fetches & preprocesses data
2. prepares facts for the resolution engine
3. runs resolution (logic safety check)
4. trains a predictor (on that ticker), predicts next-day/next-week price
5. computes volatility + risk heuristics
6. returns final recommendation
"""

from typing import Dict, Any
import numpy as np

from stock_data import StockDataFetcher
from preprocessor import StockPreprocessor
from ica_analysis import ICAAnalyzer
from predictor import StockPredictor
from clustering import StockClusterer
from resolution import ResolutionEngine

class AdvisorAgent:
    def __init__(self, universe_tickers=None):
        self.fetcher = StockDataFetcher()
        self.preprocessor = StockPreprocessor()
        self.ica = ICAAnalyzer(n_components=3)
        self.predictor = StockPredictor()
        self.clusterer = StockClusterer(n_clusters=4)
        if universe_tickers is None:
            self.universe = list(self.fetcher.stock_info.keys())
        else:
            self.universe = universe_tickers

    def perception_and_preprocess(self, tickers=None, period='2y'):
        """Fetch multiple tickers, preprocess, return dataframe"""
        if tickers is None:
            tickers = self.universe
        raw = self.fetcher.fetch_multiple_stocks(tickers)
        if raw is None:
            raise RuntimeError("No data fetched")
        processed = self.preprocessor.add_technical_indicators(raw)
        return raw, processed

    def build_facts_for_ticker(self, processed_df, ticker, vol_threshold=0.3, price_min=None):
        """
        Returns a facts dict expected by resolution engine:
        {
          'sector': 'Tech',
          'volatility': 0.023,
          'price': 150.2,
          'Tech': True/False,
          'Oil': True/False,
          'LowVolatility': True/False,
          'HighPrice': True/False
        }
        """
        t_df = processed_df[processed_df['Ticker'] == ticker].sort_values('Date')
        if t_df.empty:
            raise RuntimeError(f"No processed data for {ticker}")
        sector = t_df['Sector'].iloc[0]
        volatility = float(t_df['Volatility'].iloc[-1]) if 'Volatility' in t_df.columns else float(t_df['Daily_Return'].std())
        price = float(t_df['Close'].iloc[-1])
        facts = {
            'sector': sector,
            'volatility': volatility,
            'price': price,
            # boolean flags for common sectors (used by resolution.py)
            'Tech': sector.lower() == 'tech',
            'Oil': sector.lower() == 'oil',
            'Finance': sector.lower() == 'finance',
            'Healthcare': sector.lower() == 'healthcare',
            'Auto': sector.lower() == 'auto',
            # derived boolean predicates
            'LowVolatility': volatility < vol_threshold,
            'HighPrice': (price >= price_min) if price_min is not None else True
        }
        return facts

    def logic_check(self, knowledge_base: list, facts_map: Dict[str, Dict[str,Any]], ticker: str):
        """
        Wraps resolution engine to check investment allowance.
        knowledge_base: list of rule dicts (same structure resolution.py expects)
        facts_map: dict mapping tickers->fact dicts
        """
        engine = ResolutionEngine(knowledge_base, facts_map)
        result = engine.check_investment(ticker)
        return result  # contains allowed, reason, steps, etc.

    def train_predictor_for_ticker(self, processed_df, ticker):
        """
        Train predictor on provided processed_df for a ticker.
        Returns results dict from StockPredictor.train_models()
        and predictor instance with best_model set.
        """
        X, y = None, None
        try:
            X, y = self.preprocessor.prepare_for_prediction(processed_df, ticker, lookback=30)
        except Exception:
            # fallback to predictor.prepare_features (tabular)
            X_tab, y_tab, _ = self.predictor.prepare_features(processed_df, ticker)
            X, y = X_tab, y_tab

        # If X is 3D (sequences), flatten last axes for simple tabular models
        if X.ndim == 3:
            # shape (n_samples, lookback, features) -> flatten to (n_samples, lookback*features)
            n_samples, lookback, feat = X.shape
            X2 = X.reshape((n_samples, lookback*feat))
            X = X2

        results = self.predictor.train_models(X, y)
        return results

    def get_latest_features_for_prediction(self, processed_df, ticker):
        """
        Prepares a single latest feature vector compatible with predictor.predict_next_day
        """
        # Try to use predictor.prepare_features and return last row's X
        X, y, features = None, None, None
        try:
            X, y, feature_cols = self.predictor.prepare_features(processed_df, ticker)
            # X is 2D tabular (n_samples, n_features)
            latest = X[-1]
            return latest
        except Exception:
            # Try sequence-based preprocess
            X_seq, y_seq = self.preprocessor.prepare_for_prediction(processed_df, ticker, lookback=30)
            if X_seq.ndim == 3:
                latest_seq = X_seq[-1]
                # flatten
                return latest_seq.flatten()
            else:
                return X_seq[-1]

    def ml_analysis_and_decision(self, processed_df, knowledge_base, ticker):
        """
        Full pipeline for a given ticker:
        - prepare facts
        - logic check via resolution
        - train predictor for ticker
        - predict next day's price
        - compute simple decision heuristics
        """
        # facts for whole universe (needed by resolution engine)
        facts_map = {}
        for t in processed_df['Ticker'].unique():
            facts_map[t] = self.build_facts_for_ticker(processed_df, t)

        # logic
        logic_result = self.logic_check(knowledge_base, facts_map, ticker)

        # ML: ICA (using price matrix for universe)
        price_matrix = self.ica.prepare_price_matrix(processed_df)
        comps, mixing = self.ica.fit_transform(price_matrix)

        # Train predictor for this ticker
        print("Training predictor (this may take time)...")
        results = self.train_predictor_for_ticker(processed_df, ticker)

        # Prepare latest features and predict
        X_seq, y_seq = self.preprocessor.prepare_for_prediction(processed_df, ticker, lookback=30)
        latest_sequence = X_seq[-1].reshape(1, -1)
        predicted_price = self.predictor.predict_next_day(latest_sequence[0])
        last_price = float(processed_df[processed_df['Ticker'] == ticker]['Close'].iloc[-1])
        predicted_return = (predicted_price - last_price) / last_price

        # volatility
        vol = facts_map[ticker]['volatility']

        # clustering (use aggregated clustering features)
        cluster_features = self.preprocessor.get_clustering_features(processed_df)
        clustered = self.clusterer.fit_predict(cluster_features)
        cluster_id = int(clustered[clustered['Ticker'] == ticker]['Cluster'].values[0])

        # decision heuristic
        if not logic_result['allowed']:
            action = 'REJECT'
        elif predicted_return > 0.05 and vol < 0.04:
            action = 'BUY'
        elif -0.02 <= predicted_return <= 0.05:
            action = 'HOLD'
        else:
            action = 'SELL'

        confidence = max(0.0, 1.0 - min(1.0, vol + max(0.0, -predicted_return)))

        output = {
            'ticker': ticker,
            'last_price': last_price,
            'predicted_price': float(predicted_price),
            'predicted_return': float(predicted_return),
            'volatility': float(vol),
            'cluster_id': cluster_id,
            'logic_allowed': logic_result['allowed'],
            'logic_reason': logic_result['reason'],
            'action': action,
            'confidence': float(confidence),
            'model_summary': {
                'best_model_name': self.predictor.best_model_name,
                'rmse': results[self.predictor.best_model_name].get('rmse'),
                'mae': results[self.predictor.best_model_name].get('mae'),
                'r2': results[self.predictor.best_model_name].get('r2')
                }

        }
        return output
