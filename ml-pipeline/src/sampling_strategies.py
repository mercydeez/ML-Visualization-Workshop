"""
Sampling Strategies for Imbalanced Data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import MiniBatchKMeans
from typing import Tuple, Dict


class SamplingStrategies:
    """Different sampling strategies for model training"""
    
    def __init__(self, df: pd.DataFrame, target_col: str = 'is_laundered'):
        self.df = df
        self.target_col = target_col
        self.feature_cols = [
            'amount', 'sender_account_age_days', 'receiver_account_age_days',
            'sender_transaction_count_30d', 'receiver_transaction_count_30d',
            'sender_avg_transaction_amount', 'is_international', 'is_high_risk_country',
            'time_since_last_transaction_hrs', 'transaction_hour', 'transaction_day_of_week',
            'amount_deviation_from_avg', 'is_round_amount'
        ]
    
    def random_sampling(self, sample_size: int, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Simple random sampling without considering class distribution
        
        Args:
            sample_size: Number of samples to select
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        sample = self.df.sample(n=sample_size, random_state=random_state)
        X = sample[self.feature_cols]
        y = sample[self.target_col]
        return X, y
    
    def stratified_sampling(self, sample_size: int, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Stratified sampling that preserves class distribution
        
        Args:
            sample_size: Number of samples to select
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        # Calculate samples per class to maintain ratio
        class_ratio = self.df[self.target_col].value_counts(normalize=True)
        
        samples = []
        for class_val in class_ratio.index:
            class_data = self.df[self.df[self.target_col] == class_val]
            n_samples = int(sample_size * class_ratio[class_val])
            class_sample = class_data.sample(n=min(n_samples, len(class_data)), random_state=random_state)
            samples.append(class_sample)
        
        sample = pd.concat(samples, ignore_index=True)
        sample = sample.sample(frac=1, random_state=random_state)  # Shuffle
        
        X = sample[self.feature_cols]
        y = sample[self.target_col]
        return X, y
    
    def cluster_based_sampling(self, sample_size: int, n_clusters: int = 50, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Cluster-based sampling to ensure coverage of feature space
        Uses K-Means to find clusters and samples from each
        
        Args:
            sample_size: Number of samples to select
            n_clusters: Number of clusters to create
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        # Normalize features for clustering
        X_all = self.df[self.feature_cols].copy()
        X_normalized = (X_all - X_all.mean()) / (X_all.std() + 1e-8)
        
        # Fit K-Means
        kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, batch_size=10000)
        clusters = kmeans.fit_predict(X_normalized)
        
        self.df['_cluster'] = clusters
        
        # Sample proportionally from each cluster
        samples_per_cluster = max(1, sample_size // n_clusters)
        
        samples = []
        for cluster_id in range(n_clusters):
            cluster_data = self.df[self.df['_cluster'] == cluster_id]
            n_samples = min(samples_per_cluster, len(cluster_data))
            if n_samples > 0:
                cluster_sample = cluster_data.sample(n=n_samples, random_state=random_state)
                samples.append(cluster_sample)
        
        sample = pd.concat(samples, ignore_index=True)
        sample = sample.drop(columns=['_cluster'])
        self.df = self.df.drop(columns=['_cluster'])
        
        # Trim or pad to exact sample size
        if len(sample) > sample_size:
            sample = sample.sample(n=sample_size, random_state=random_state)
        
        X = sample[self.feature_cols]
        y = sample[self.target_col]
        return X, y
    
    def get_full_test_set(self, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Get a stratified test set from the full dataset
        
        Args:
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        _, test_data = train_test_split(
            self.df, 
            test_size=test_size, 
            stratify=self.df[self.target_col],
            random_state=random_state
        )
        
        X_test = test_data[self.feature_cols]
        y_test = test_data[self.target_col]
        return X_test, y_test


def compare_sample_distributions(samples: Dict[str, Tuple[pd.DataFrame, pd.Series]]) -> pd.DataFrame:
    """
    Compare class distributions across different sampling strategies
    
    Args:
        samples: Dictionary mapping strategy name to (X, y) tuples
        
    Returns:
        DataFrame with distribution comparison
    """
    results = []
    
    for strategy_name, (X, y) in samples.items():
        class_counts = y.value_counts()
        total = len(y)
        
        results.append({
            'strategy': strategy_name,
            'total_samples': total,
            'class_0_count': class_counts.get(0, 0),
            'class_1_count': class_counts.get(1, 0),
            'class_0_pct': class_counts.get(0, 0) / total * 100,
            'class_1_pct': class_counts.get(1, 0) / total * 100,
            'imbalance_ratio': class_counts.get(0, 1) / max(class_counts.get(1, 1), 1)
        })
    
    return pd.DataFrame(results)
