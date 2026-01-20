"""
Synthetic Money Laundering Transaction Data Generator
Generates 1M+ imbalanced transactions for ML training
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import hashlib
import os
from typing import Tuple

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
NUM_RECORDS = 1_000_000
FRAUD_RATIO = 0.015  # 1.5% fraud rate
OUTPUT_PATH = "/app/data/transactions.parquet"
CSV_OUTPUT_PATH = "/app/data/transactions.csv"

# Country codes
HIGH_RISK_COUNTRIES = ['AF', 'IR', 'KP', 'SY', 'YE', 'MM', 'LY', 'SO', 'SD', 'VE']
NORMAL_COUNTRIES = ['US', 'GB', 'DE', 'FR', 'JP', 'AU', 'CA', 'SG', 'AE', 'IN', 'BR', 'MX']
ALL_COUNTRIES = HIGH_RISK_COUNTRIES + NORMAL_COUNTRIES

# Transaction channels
CHANNELS = ['mobile', 'web', 'branch', 'ATM']


def generate_transaction_id(index: int) -> str:
    """Generate unique transaction ID"""
    return hashlib.md5(f"txn_{index}_{np.random.randint(0, 1000000)}".encode()).hexdigest()[:16].upper()


def generate_timestamps(n: int) -> pd.Series:
    """Generate transaction timestamps spread over 1 year"""
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)
    
    # Generate random timestamps
    time_range = (end_date - start_date).total_seconds()
    random_seconds = np.random.uniform(0, time_range, n)
    timestamps = [start_date + timedelta(seconds=s) for s in random_seconds]
    
    return pd.Series(timestamps)


def generate_normal_transactions(n: int) -> pd.DataFrame:
    """Generate legitimate transaction patterns"""
    
    df = pd.DataFrame()
    
    # Transaction amounts - log-normal distribution centered around typical amounts
    df['amount'] = np.random.lognormal(mean=5.5, sigma=1.5, size=n)
    df['amount'] = np.clip(df['amount'], 10, 500000)  # Clip to reasonable range
    
    # Account ages - established accounts
    df['sender_account_age_days'] = np.random.exponential(scale=365, size=n) + 30
    df['receiver_account_age_days'] = np.random.exponential(scale=365, size=n) + 30
    
    # Transaction history - regular activity
    df['sender_transaction_count_30d'] = np.random.poisson(lam=15, size=n)
    df['receiver_transaction_count_30d'] = np.random.poisson(lam=12, size=n)
    
    # Average transaction amounts
    df['sender_avg_transaction_amount'] = df['amount'] * np.random.uniform(0.7, 1.3, n)
    
    # International transactions - 10% are international
    df['is_international'] = np.random.choice([0, 1], size=n, p=[0.9, 0.1])
    
    # High risk country - rare for normal transactions
    df['is_high_risk_country'] = np.random.choice([0, 1], size=n, p=[0.98, 0.02])
    
    # Time between transactions
    df['time_since_last_transaction_hrs'] = np.random.exponential(scale=24, size=n)
    
    # Round amounts - sometimes
    df['is_round_amount'] = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    
    # Countries
    df['sender_country_code'] = np.random.choice(NORMAL_COUNTRIES, size=n)
    receiver_countries = np.where(
        df['is_high_risk_country'] == 1,
        np.random.choice(HIGH_RISK_COUNTRIES, size=n),
        np.random.choice(NORMAL_COUNTRIES, size=n)
    )
    df['receiver_country_code'] = receiver_countries
    
    # Channels - normal distribution
    df['channel'] = np.random.choice(CHANNELS, size=n, p=[0.4, 0.35, 0.15, 0.1])
    
    return df


def generate_fraudulent_transactions(n: int) -> pd.DataFrame:
    """Generate money laundering transaction patterns"""
    
    df = pd.DataFrame()
    
    # Layering pattern: Multiple transactions, often round amounts
    # Structuring pattern: Just under reporting thresholds
    
    # Transaction amounts - bimodal: either small structuring or large layering
    small_amounts = np.random.uniform(8000, 9900, n // 2)  # Just under $10K threshold
    large_amounts = np.random.lognormal(mean=9, sigma=1.2, size=n - n // 2)
    large_amounts = np.clip(large_amounts, 10000, 2000000)
    df['amount'] = np.concatenate([small_amounts, large_amounts])
    np.random.shuffle(df['amount'].values)
    
    # Account ages - newer accounts more suspicious
    df['sender_account_age_days'] = np.random.exponential(scale=60, size=n) + 5
    df['receiver_account_age_days'] = np.random.exponential(scale=45, size=n) + 3
    
    # Transaction history - either very low or unusually high (burst activity)
    burst_accounts = np.random.choice([True, False], size=n, p=[0.3, 0.7])
    df['sender_transaction_count_30d'] = np.where(
        burst_accounts,
        np.random.poisson(lam=50, size=n),  # Burst
        np.random.poisson(lam=3, size=n)     # Low activity
    )
    df['receiver_transaction_count_30d'] = np.random.poisson(lam=5, size=n)
    
    # Average transaction amounts - current often deviates significantly
    df['sender_avg_transaction_amount'] = df['amount'] * np.random.uniform(0.1, 0.5, n)
    
    # International transactions - higher rate
    df['is_international'] = np.random.choice([0, 1], size=n, p=[0.4, 0.6])
    
    # High risk country - much higher rate
    df['is_high_risk_country'] = np.random.choice([0, 1], size=n, p=[0.5, 0.5])
    
    # Time between transactions - rapid fire or dormant then active
    rapid_txns = np.random.choice([True, False], size=n, p=[0.4, 0.6])
    df['time_since_last_transaction_hrs'] = np.where(
        rapid_txns,
        np.random.uniform(0.1, 2, n),        # Very rapid
        np.random.exponential(scale=200, size=n)   # Long dormant
    )
    
    # Round amounts - very common in laundering
    df['is_round_amount'] = np.random.choice([0, 1], size=n, p=[0.3, 0.7])
    
    # Countries - higher chance of high-risk
    sender_high_risk = np.random.choice([True, False], size=n, p=[0.3, 0.7])
    df['sender_country_code'] = np.where(
        sender_high_risk,
        np.random.choice(HIGH_RISK_COUNTRIES, size=n),
        np.random.choice(NORMAL_COUNTRIES, size=n)
    )
    df['receiver_country_code'] = np.where(
        df['is_high_risk_country'] == 1,
        np.random.choice(HIGH_RISK_COUNTRIES, size=n),
        np.random.choice(NORMAL_COUNTRIES, size=n)
    )
    
    # Channels - less mobile, more web/branch
    df['channel'] = np.random.choice(CHANNELS, size=n, p=[0.2, 0.45, 0.3, 0.05])
    
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based and derived features"""
    
    # Transaction time features
    df['transaction_hour'] = df['timestamp'].dt.hour
    df['transaction_day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Amount deviation from average
    df['amount_deviation_from_avg'] = (
        (df['amount'] - df['sender_avg_transaction_amount']) / 
        (df['sender_avg_transaction_amount'] + 1)
    )
    
    # Clip extreme values
    df['amount_deviation_from_avg'] = np.clip(df['amount_deviation_from_avg'], -10, 100)
    
    return df


def generate_dataset() -> pd.DataFrame:
    """Main function to generate the complete dataset"""
    
    print(f"Generating {NUM_RECORDS:,} transactions with {FRAUD_RATIO*100}% fraud rate...")
    
    n_fraud = int(NUM_RECORDS * FRAUD_RATIO)
    n_normal = NUM_RECORDS - n_fraud
    
    print(f"  - Normal transactions: {n_normal:,}")
    print(f"  - Fraudulent transactions: {n_fraud:,}")
    
    # Generate transactions
    print("Generating normal transactions...")
    normal_df = generate_normal_transactions(n_normal)
    normal_df['is_laundered'] = 0
    
    print("Generating fraudulent transactions...")
    fraud_df = generate_fraudulent_transactions(n_fraud)
    fraud_df['is_laundered'] = 1
    
    # Combine
    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Add transaction IDs
    print("Generating transaction IDs...")
    df['transaction_id'] = [generate_transaction_id(i) for i in range(len(df))]
    
    # Add timestamps
    print("Generating timestamps...")
    df['timestamp'] = generate_timestamps(len(df))
    
    # Add derived features
    print("Adding derived features...")
    df = add_derived_features(df)
    
    # Reorder columns
    column_order = [
        'transaction_id', 'timestamp', 'amount',
        'sender_account_age_days', 'receiver_account_age_days',
        'sender_transaction_count_30d', 'receiver_transaction_count_30d',
        'sender_avg_transaction_amount', 'is_international', 'is_high_risk_country',
        'time_since_last_transaction_hrs', 'transaction_hour', 'transaction_day_of_week',
        'amount_deviation_from_avg', 'is_round_amount',
        'sender_country_code', 'receiver_country_code', 'channel',
        'is_laundered'
    ]
    df = df[column_order]
    
    return df


def save_dataset(df: pd.DataFrame):
    """Save dataset to parquet and CSV"""
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    # Save as parquet (efficient for large datasets)
    print(f"Saving to {OUTPUT_PATH}...")
    df.to_parquet(OUTPUT_PATH, index=False, engine='pyarrow')
    
    # Save a sample as CSV for quick inspection
    print(f"Saving sample to {CSV_OUTPUT_PATH}...")
    df.head(10000).to_csv(CSV_OUTPUT_PATH, index=False)
    
    print(f"\nDataset saved successfully!")
    print(f"  - Full dataset: {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH) / 1e6:.2f} MB)")
    print(f"  - Sample CSV: {CSV_OUTPUT_PATH}")


def print_dataset_stats(df: pd.DataFrame):
    """Print dataset statistics"""
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    print(f"\nClass Distribution:")
    class_counts = df['is_laundered'].value_counts()
    print(f"  - Normal (0):     {class_counts[0]:,} ({class_counts[0]/len(df)*100:.2f}%)")
    print(f"  - Laundered (1):  {class_counts[1]:,} ({class_counts[1]/len(df)*100:.2f}%)")
    print(f"  - Imbalance Ratio: 1:{class_counts[0]//class_counts[1]}")
    
    print(f"\nAmount Statistics:")
    print(f"  - Mean: ${df['amount'].mean():,.2f}")
    print(f"  - Median: ${df['amount'].median():,.2f}")
    print(f"  - Max: ${df['amount'].max():,.2f}")
    
    print(f"\nFeature Types:")
    print(f"  - Numeric: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"  - Categorical: {len(df.select_dtypes(include=['object']).columns)}")
    print(f"  - Datetime: {len(df.select_dtypes(include=['datetime64']).columns)}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # Generate dataset
    df = generate_dataset()
    
    # Print statistics
    print_dataset_stats(df)
    
    # Save dataset
    save_dataset(df)
    
    print("\nData generation complete!")
