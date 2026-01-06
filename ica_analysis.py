"""
ICA Analysis Module - Separates signals from noise
Unit III: Data Processing with ICA (Independent Component Analysis)
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

class ICAAnalyzer:
    """Applies ICA to separate independent signals in stock data"""
    
    def __init__(self, n_components=3):
        """
        Args:
            n_components (int): Number of independent components to extract
        """
        self.n_components = n_components
        self.ica = FastICA(n_components=n_components, random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.components = None
        self.mixing_matrix = None
    
    def prepare_price_matrix(self, df):
        """
        Prepare price data matrix for ICA
        Each row is a time step, each column is a stock
        
        Args:
            df (DataFrame): Stock data with Date, Ticker, Close
        
        Returns:
            DataFrame: Pivot table (Date x Stocks)
        """
        # Pivot to get stocks as columns
        price_matrix = df.pivot(index='Date', columns='Ticker', values='Close')
        
        # Forward fill missing values
        price_matrix.fillna(method='ffill', inplace=True)
        price_matrix.fillna(method='bfill', inplace=True)
        
        print(f"✓ Price matrix shape: {price_matrix.shape}")
        print(f"  Dates: {len(price_matrix)}")
        print(f"  Stocks: {list(price_matrix.columns)}")
        
        return price_matrix
    
    def fit_transform(self, price_matrix):
        """
        Apply ICA to separate independent components
        
        Args:
            price_matrix (DataFrame): Date x Stocks matrix
        
        Returns:
            components (DataFrame): Independent components
            mixing_matrix (DataFrame): How stocks mix to form components
        """
        # Standardize the data (important for ICA)
        X_scaled = self.scaler.fit_transform(price_matrix)
        
        # Apply ICA
        print(f"\n🔍 Applying ICA with {self.n_components} components...")
        S = self.ica.fit_transform(X_scaled)  # Independent components
        A = self.ica.mixing_  # Mixing matrix
        
        # Convert to DataFrames for easier interpretation
        self.components = pd.DataFrame(
            S,
            index=price_matrix.index,
            columns=[f'IC_{i+1}' for i in range(self.n_components)]
        )
        
        self.mixing_matrix = pd.DataFrame(
            A,
            index=price_matrix.columns,
            columns=[f'IC_{i+1}' for i in range(self.n_components)]
        )
        
        print("✓ ICA complete!")
        print(f"  Components shape: {self.components.shape}")
        print(f"  Mixing matrix shape: {self.mixing_matrix.shape}")
        
        return self.components, self.mixing_matrix
    
    def interpret_components(self):
        """
        Interpret what each independent component represents
        
        Returns:
            dict: Interpretation of each component
        """
        interpretations = {}
        
        for col in self.mixing_matrix.columns:
            # Find which stocks contribute most to this component
            contributions = self.mixing_matrix[col].abs().sort_values(ascending=False)
            top_stocks = contributions.head(3)
            
            interpretation = {
                'top_stocks': list(top_stocks.index),
                'weights': list(top_stocks.values),
                'variance': self.components[col].var()
            }
            
            interpretations[col] = interpretation
        
        return interpretations
    
    def visualize_components(self, save_path=None):
        """
        Visualize the independent components over time
        
        Args:
            save_path (str): Path to save figure (optional)
        """
        fig, axes = plt.subplots(self.n_components, 1, figsize=(12, 3*self.n_components))
        
        if self.n_components == 1:
            axes = [axes]
        
        for i, col in enumerate(self.components.columns):
            axes[i].plot(self.components.index, self.components[col], linewidth=1)
            axes[i].set_title(f'{col} - Independent Signal', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Date')
            axes[i].set_ylabel('Signal Strength')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def visualize_mixing_matrix(self, save_path=None):
        """
        Visualize how stocks contribute to each component
        
        Args:
            save_path (str): Path to save figure (optional)
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create heatmap
        im = ax.imshow(self.mixing_matrix.T, cmap='RdBu_r', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(range(len(self.mixing_matrix.index)))
        ax.set_xticklabels(self.mixing_matrix.index, rotation=45, ha='right')
        ax.set_yticks(range(len(self.mixing_matrix.columns)))
        ax.set_yticklabels(self.mixing_matrix.columns)
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Contribution Weight')
        
        ax.set_title('ICA Mixing Matrix - Stock Contributions to Components', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Stocks')
        ax.set_ylabel('Independent Components')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def get_denoised_prices(self, price_matrix, keep_components=None):
        """
        Reconstruct stock prices using only selected components (denoising)
        
        Args:
            price_matrix (DataFrame): Original price matrix
            keep_components (list): Indices of components to keep (e.g., [0, 1])
        
        Returns:
            DataFrame: Denoised prices
        """
        if keep_components is None:
            keep_components = list(range(self.n_components))
        
        # Get scaled data
        X_scaled = self.scaler.transform(price_matrix)
        
        # Reconstruct using only selected components
        S = self.components.values
        A = self.mixing_matrix.values
        
        # Zero out unwanted components
        S_filtered = S.copy()
        for i in range(self.n_components):
            if i not in keep_components:
                S_filtered[:, i] = 0
        
        # Reconstruct
        X_reconstructed = S_filtered @ A.T
        X_reconstructed = self.scaler.inverse_transform(X_reconstructed)
        
        denoised = pd.DataFrame(
            X_reconstructed,
            index=price_matrix.index,
            columns=price_matrix.columns
        )
        
        print(f"✓ Reconstructed prices using components: {keep_components}")
        
        return denoised


# Test the module
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from stock_data import StockDataFetcher
    
    print("="*60)
    print("TESTING ICA ANALYZER")
    print("="*60)
    
    # Fetch data
    fetcher = StockDataFetcher()
    raw_data = fetcher.fetch_multiple_stocks()
    
    if raw_data is not None:
        # Initialize ICA
        ica_analyzer = ICAAnalyzer(n_components=3)
        
        # Prepare price matrix
        print("\n--- Preparing Price Matrix ---")
        price_matrix = ica_analyzer.prepare_price_matrix(raw_data)
        
        # Apply ICA
        print("\n--- Applying ICA ---")
        components, mixing = ica_analyzer.fit_transform(price_matrix)
        
        print("\n--- Independent Components ---")
        print(components.head())
        
        print("\n--- Mixing Matrix (Stock Contributions) ---")
        print(mixing)
        
        # Interpret components
        print("\n--- Component Interpretations ---")
        interpretations = ica_analyzer.interpret_components()
        for comp, interp in interpretations.items():
            print(f"\n{comp}:")
            print(f"  Top stocks: {interp['top_stocks']}")
            print(f"  Weights: {[f'{w:.3f}' for w in interp['weights']]}")
            print(f"  Variance: {interp['variance']:.3f}")
        
        # Visualize (optional - will show plots)
        print("\n--- Generating Visualizations ---")
        ica_analyzer.visualize_components()
        ica_analyzer.visualize_mixing_matrix()