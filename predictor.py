"""
Stock Price Predictor Module
Unit IV: Machine Learning - Regression for Price Prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

class StockPredictor:
    """Predicts future stock prices using regression models"""
    
    def __init__(self):
        self.models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
        }
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        self.feature_importance = None
    
    def prepare_features(self, df, ticker):
        """
        Prepare features for prediction
        
        Args:
            df (DataFrame): Preprocessed stock data with indicators
            ticker (str): Stock ticker
        
        Returns:
            X (array): Features
            y (array): Target (next day closing price)
        """
        ticker_df = df[df['Ticker'] == ticker].sort_values('Date').copy()
        
        # Features to use
        feature_cols = ['Close', 'Volume', 'MA_7', 'MA_30', 'Daily_Return', 
                       'Volatility', 'RSI', 'Momentum_7', 'Volume_Change']
        
        # Create target: next day's closing price
        ticker_df['Target'] = ticker_df['Close'].shift(-1)
        
        # Remove last row (no target for it)
        ticker_df = ticker_df[:-1]
        
        # Remove any NaN values
        ticker_df = ticker_df.dropna()
        
        X = ticker_df[feature_cols].values
        y = ticker_df['Target'].values
        
        print(f"✓ Prepared {len(X)} samples for {ticker}")
        print(f"  Features: {feature_cols}")
        print(f"  X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y, feature_cols
    
    def train_models(self, X, y):
        """
        Train multiple models and compare performance
        
        Args:
            X (array): Features
            y (array): Target values
        
        Returns:
            dict: Results for each model
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False  # Don't shuffle for time series
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n{'='*60}")
        print("TRAINING MODELS")
        print(f"{'='*60}")
        print(f"Train samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        results = {}
        best_rmse = float('inf')
        
        for name, model in self.models.items():
            print(f"\n--- Training {name} ---")
            
            # Train
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            # Evaluate
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_r2 = r2_score(y_test, y_pred_test)
            
            results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': y_pred_test,
                'actual': y_test
            }
            
            print(f"  Train RMSE: ${train_rmse:.2f}")
            print(f"  Test RMSE: ${test_rmse:.2f}")
            print(f"  Test MAE: ${test_mae:.2f}")
            print(f"  Test R²: {test_r2:.4f}")
            
            # Track best model
            if test_rmse < best_rmse:
                best_rmse = test_rmse
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {self.best_model_name} (RMSE: ${best_rmse:.2f})")
        print(f"{'='*60}")
        
        # Get feature importance for best model
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = self.best_model.feature_importances_
        
        return results
    
    def predict_next_day(self, X_latest):
        """
        Predict the next day's closing price
        
        Args:
            X_latest (array): Most recent features (1D array)
        
        Returns:
            float: Predicted price
        """
        if self.best_model is None:
            raise ValueError("Model not trained yet!")
        
        X_scaled = self.scaler.transform(X_latest.reshape(1, -1))
        prediction = self.best_model.predict(X_scaled)[0]
        
        return prediction
    
    def visualize_results(self, results, ticker, save_path=None):
        """
        Visualize prediction results
        
        Args:
            results (dict): Results from train_models
            ticker (str): Stock ticker
            save_path (str): Path to save figure (optional)
        """
        n_models = len(results)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        # Plot 1: Comparison of actual vs predicted (best model only)
        best_result = results[self.best_model_name]
        actual = best_result['actual']
        predicted = best_result['predictions']
        
        axes[0].plot(actual, label='Actual', linewidth=2, alpha=0.7)
        axes[0].plot(predicted, label='Predicted', linewidth=2, alpha=0.7)
        axes[0].set_title(f'{self.best_model_name} - Actual vs Predicted', fontweight='bold')
        axes[0].set_xlabel('Time Step')
        axes[0].set_ylabel('Price ($)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Scatter plot (actual vs predicted)
        axes[1].scatter(actual, predicted, alpha=0.5)
        axes[1].plot([actual.min(), actual.max()], [actual.min(), actual.max()], 
                    'r--', linewidth=2, label='Perfect Prediction')
        axes[1].set_title(f'{self.best_model_name} - Prediction Scatter', fontweight='bold')
        axes[1].set_xlabel('Actual Price ($)')
        axes[1].set_ylabel('Predicted Price ($)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Model comparison (RMSE)
        model_names = list(results.keys())
        rmse_values = [results[name]['test_rmse'] for name in model_names]
        
        axes[2].bar(model_names, rmse_values, color=['skyblue', 'lightgreen', 'lightcoral'])
        axes[2].set_title('Model Comparison - RMSE', fontweight='bold')
        axes[2].set_ylabel('RMSE ($)')
        axes[2].tick_params(axis='x', rotation=45)
        axes[2].grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Feature importance (if available)
        if self.feature_importance is not None:
            feature_names = ['Close', 'Volume', 'MA_7', 'MA_30', 'Daily_Return', 
                           'Volatility', 'RSI', 'Momentum_7', 'Volume_Change']
            
            # Sort by importance
            indices = np.argsort(self.feature_importance)[::-1]
            
            axes[3].barh(range(len(feature_names)), 
                        self.feature_importance[indices],
                        color='steelblue')
            axes[3].set_yticks(range(len(feature_names)))
            axes[3].set_yticklabels([feature_names[i] for i in indices])
            axes[3].set_title(f'Feature Importance - {self.best_model_name}', fontweight='bold')
            axes[3].set_xlabel('Importance')
            axes[3].grid(True, alpha=0.3, axis='x')
        else:
            axes[3].text(0.5, 0.5, 'Feature importance\nnot available\nfor this model',
                        ha='center', va='center', fontsize=12)
            axes[3].set_title('Feature Importance', fontweight='bold')
        
        plt.suptitle(f'Stock Price Prediction Analysis - {ticker}', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def get_performance_summary(self, results):
        """
        Get a summary table of model performance
        
        Args:
            results (dict): Results from train_models
        
        Returns:
            DataFrame: Performance comparison
        """
        summary = []
        
        for name, result in results.items():
            summary.append({
                'Model': name,
                'Train RMSE': f"${result['train_rmse']:.2f}",
                'Test RMSE': f"${result['test_rmse']:.2f}",
                'Test MAE': f"${result['test_mae']:.2f}",
                'Test R²': f"{result['test_r2']:.4f}"
            })
        
        return pd.DataFrame(summary)


# Test the module
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from stock_data import StockDataFetcher
    from preprocessor import StockPreprocessor
    
    print("="*60)
    print("TESTING STOCK PREDICTOR")
    print("="*60)
    
    # Fetch and preprocess data
    fetcher = StockDataFetcher()
    raw_data = fetcher.fetch_multiple_stocks(['AAPL'])
    
    if raw_data is not None:
        preprocessor = StockPreprocessor()
        processed_data = preprocessor.add_technical_indicators(raw_data)
        
        # Initialize predictor
        predictor = StockPredictor()
        
        # Prepare features
        print("\n--- Preparing Features ---")
        X, y, feature_cols = predictor.prepare_features(processed_data, 'AAPL')
        
        # Train models
        print("\n--- Training Models ---")
        results = predictor.train_models(X, y)
        
        # Performance summary
        print("\n--- Performance Summary ---")
        summary = predictor.get_performance_summary(results)
        print(summary.to_string(index=False))
        
        # Predict next day
        print("\n--- Predicting Next Day ---")
        latest_features = X[-1]  # Most recent data
        next_day_price = predictor.predict_next_day(latest_features)
        current_price = y[-1]
        change = ((next_day_price - current_price) / current_price) * 100
        
        print(f"Current Price: ${current_price:.2f}")
        print(f"Predicted Next Day: ${next_day_price:.2f}")
        print(f"Expected Change: {change:+.2f}%")
        
        # Visualize
        print("\n--- Generating Visualizations ---")
        predictor.visualize_results(results, 'AAPL')