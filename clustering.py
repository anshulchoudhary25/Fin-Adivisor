"""
Stock Clustering Module
Unit IV: Machine Learning - Unsupervised Learning (Clustering)
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

class StockClusterer:
    """Clusters stocks to find similar movement patterns"""
    
    def __init__(self, n_clusters=4):
        """
        Args:
            n_clusters (int): Number of clusters to create
        """
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.labels = None
        self.cluster_centers = None
    
    def prepare_clustering_features(self, df):
        """
        Prepare features for clustering
        
        Args:
            df (DataFrame): Preprocessed stock data
        
        Returns:
            DataFrame: Features per stock for clustering
        """
        features = []
        
        for ticker in df['Ticker'].unique():
            ticker_df = df[df['Ticker'] == ticker]
            
            feature_dict = {
                'Ticker': ticker,
                'Sector': ticker_df['Sector'].iloc[0],
                'Avg_Return': ticker_df['Daily_Return'].mean(),
                'Return_Std': ticker_df['Daily_Return'].std(),
                'Avg_Volatility': ticker_df['Volatility'].mean(),
                'Avg_Volume': ticker_df['Volume'].mean(),
                'Price_Change': (ticker_df['Close'].iloc[-1] - ticker_df['Close'].iloc[0]) / ticker_df['Close'].iloc[0],
                'Avg_RSI': ticker_df['RSI'].mean(),
                'Max_Drawdown': (ticker_df['Close'].cummax() - ticker_df['Close']).max() / ticker_df['Close'].cummax().max()
            }
            
            features.append(feature_dict)
        
        feature_df = pd.DataFrame(features)
        print(f"✓ Prepared clustering features for {len(feature_df)} stocks")
        print(f"  Features: {list(feature_df.columns[2:])}")  # Skip Ticker and Sector
        
        return feature_df
    
    def find_optimal_clusters(self, X, max_k=8):
        """
        Find optimal number of clusters using elbow method and silhouette score
        
        Args:
            X (array): Feature matrix
            max_k (int): Maximum number of clusters to test
        
        Returns:
            dict: Metrics for different k values
        """
        inertias = []
        silhouette_scores = []
        k_range = range(2, min(max_k + 1, len(X)))
        
        print(f"\n{'='*60}")
        print("FINDING OPTIMAL NUMBER OF CLUSTERS")
        print(f"{'='*60}")
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            
            inertias.append(kmeans.inertia_)
            sil_score = silhouette_score(X, labels)
            silhouette_scores.append(sil_score)
            
            print(f"k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={sil_score:.3f}")
        
        return {
            'k_values': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores
        }
    
    def fit_predict(self, feature_df):
        """
        Perform clustering on stocks
        
        Args:
            feature_df (DataFrame): Features prepared for clustering
        
        Returns:
            DataFrame: Original features with cluster labels
        """
        # Extract features (skip Ticker and Sector)
        feature_cols = feature_df.columns[2:]
        X = feature_df[feature_cols].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform clustering
        print(f"\n{'='*60}")
        print(f"PERFORMING K-MEANS CLUSTERING (k={self.n_clusters})")
        print(f"{'='*60}")
        
        self.labels = self.kmeans.fit_predict(X_scaled)
        self.cluster_centers = self.kmeans.cluster_centers_
        
        # Calculate silhouette score
        sil_score = silhouette_score(X_scaled, self.labels)
        print(f"✓ Clustering complete!")
        print(f"  Silhouette Score: {sil_score:.3f}")
        print(f"  Inertia: {self.kmeans.inertia_:.2f}")
        
        # Add cluster labels to dataframe
        feature_df['Cluster'] = self.labels
        
        # Apply PCA for visualization
        X_pca = self.pca.fit_transform(X_scaled)
        feature_df['PCA1'] = X_pca[:, 0]
        feature_df['PCA2'] = X_pca[:, 1]
        
        return feature_df
    
    def analyze_clusters(self, clustered_df):
        """
        Analyze characteristics of each cluster
        
        Args:
            clustered_df (DataFrame): DataFrame with cluster labels
        
        Returns:
            dict: Analysis of each cluster
        """
        print(f"\n{'='*60}")
        print("CLUSTER ANALYSIS")
        print(f"{'='*60}")
        
        cluster_analysis = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_stocks = clustered_df[clustered_df['Cluster'] == cluster_id]
            
            print(f"\n--- Cluster {cluster_id} ({len(cluster_stocks)} stocks) ---")
            print(f"Stocks: {', '.join(cluster_stocks['Ticker'].values)}")
            print(f"Sectors: {', '.join(cluster_stocks['Sector'].values)}")
            
            analysis = {
                'stocks': list(cluster_stocks['Ticker'].values),
                'sectors': list(cluster_stocks['Sector'].values),
                'count': len(cluster_stocks),
                'avg_return': cluster_stocks['Avg_Return'].mean(),
                'avg_volatility': cluster_stocks['Avg_Volatility'].mean(),
                'avg_rsi': cluster_stocks['Avg_RSI'].mean()
            }
            
            print(f"Avg Return: {analysis['avg_return']:.4f}")
            print(f"Avg Volatility: {analysis['avg_volatility']:.4f}")
            print(f"Avg RSI: {analysis['avg_rsi']:.2f}")
            
            cluster_analysis[f'Cluster_{cluster_id}'] = analysis
        
        return cluster_analysis
    
    def visualize_clusters(self, clustered_df, save_path=None):
        """
        Visualize clusters using PCA projection
        
        Args:
            clustered_df (DataFrame): DataFrame with PCA components
            save_path (str): Path to save figure (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Cluster visualization
        colors = plt.cm.Set3(np.linspace(0, 1, self.n_clusters))
        
        for cluster_id in range(self.n_clusters):
            cluster_data = clustered_df[clustered_df['Cluster'] == cluster_id]
            
            axes[0].scatter(
                cluster_data['PCA1'],
                cluster_data['PCA2'],
                c=[colors[cluster_id]],
                label=f'Cluster {cluster_id}',
                s=200,
                alpha=0.7,
                edgecolors='black',
                linewidth=1.5
            )
            
            # Add stock labels
            for _, row in cluster_data.iterrows():
                axes[0].annotate(
                    row['Ticker'],
                    (row['PCA1'], row['PCA2']),
                    fontsize=9,
                    fontweight='bold',
                    ha='center',
                    va='center'
                )
        
        axes[0].set_xlabel('First Principal Component', fontsize=12)
        axes[0].set_ylabel('Second Principal Component', fontsize=12)
        axes[0].set_title('Stock Clusters - PCA Projection', fontsize=14, fontweight='bold')
        axes[0].legend(loc='best')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Cluster characteristics heatmap
        cluster_features = []
        
        for cluster_id in range(self.n_clusters):
            cluster_data = clustered_df[clustered_df['Cluster'] == cluster_id]
            cluster_features.append({
                'Cluster': f'C{cluster_id}',
                'Avg Return': cluster_data['Avg_Return'].mean(),
                'Volatility': cluster_data['Avg_Volatility'].mean(),
                'RSI': cluster_data['Avg_RSI'].mean() / 100,  # Normalize
                'Volume': cluster_data['Avg_Volume'].mean() / cluster_data['Avg_Volume'].max()
            })
        
        heatmap_df = pd.DataFrame(cluster_features).set_index('Cluster')
        
        sns.heatmap(
            heatmap_df.T,
            annot=True,
            fmt='.3f',
            cmap='coolwarm',
            center=0,
            ax=axes[1],
            cbar_kws={'label': 'Normalized Value'}
        )
        
        axes[1].set_title('Cluster Characteristics', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Cluster')
        axes[1].set_ylabel('Feature')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved plot to {save_path}")
        else:
            plt.show()
    
    def recommend_diversification(self, clustered_df, current_holdings):
        """
        Recommend stocks for diversification
        
        Args:
            clustered_df (DataFrame): DataFrame with cluster labels
            current_holdings (list): List of currently held tickers
        
        Returns:
            list: Recommended stocks from different clusters
        """
        print(f"\n{'='*60}")
        print("DIVERSIFICATION RECOMMENDATIONS")
        print(f"{'='*60}")
        
        # Find clusters of current holdings
        current_clusters = clustered_df[clustered_df['Ticker'].isin(current_holdings)]['Cluster'].unique()
        
        print(f"Current Holdings: {', '.join(current_holdings)}")
        print(f"Holdings are in clusters: {current_clusters}")
        
        # Recommend stocks from other clusters
        recommendations = []
        
        for cluster_id in range(self.n_clusters):
            if cluster_id not in current_clusters:
                cluster_stocks = clustered_df[clustered_df['Cluster'] == cluster_id]
                
                # Pick stock with best return/volatility ratio
                cluster_stocks['Sharpe'] = cluster_stocks['Avg_Return'] / cluster_stocks['Avg_Volatility']
                best_stock = cluster_stocks.nlargest(1, 'Sharpe').iloc[0]
                
                recommendations.append({
                    'Ticker': best_stock['Ticker'],
                    'Cluster': cluster_id,
                    'Sector': best_stock['Sector'],
                    'Reason': f"Different cluster ({cluster_id}), good risk/return ratio"
                })
        
        print(f"\n✓ Recommended stocks for diversification:")
        for rec in recommendations:
            print(f"  • {rec['Ticker']} ({rec['Sector']}) - {rec['Reason']}")
        
        return recommendations


# Test the module
if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from stock_data import StockDataFetcher
    from preprocessor import StockPreprocessor
    
    print("="*60)
    print("TESTING STOCK CLUSTERER")
    print("="*60)
    
    # Fetch and preprocess data
    fetcher = StockDataFetcher()
    raw_data = fetcher.fetch_multiple_stocks()
    
    if raw_data is not None:
        preprocessor = StockPreprocessor()
        processed_data = preprocessor.add_technical_indicators(raw_data)
        
        # Initialize clusterer
        clusterer = StockClusterer(n_clusters=4)
        
        # Prepare features
        print("\n--- Preparing Clustering Features ---")
        feature_df = clusterer.prepare_clustering_features(processed_data)
        print(feature_df)
        
        # Perform clustering
        clustered_df = clusterer.fit_predict(feature_df)
        
        # Analyze clusters
        analysis = clusterer.analyze_clusters(clustered_df)
        
        # Visualize
        print("\n--- Generating Visualizations ---")
        clusterer.visualize_clusters(clustered_df)
        
        # Diversification recommendation
        current_holdings = ['AAPL', 'MSFT']
        clusterer.recommend_diversification(clustered_df, current_holdings)