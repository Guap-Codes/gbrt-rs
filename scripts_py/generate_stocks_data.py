#!/usr/bin/env python3
"""
Generate realistic synthetic stock market data for gradient boosting testing.
Creates a CSV with 1000 rows of stock features for only trading days (Mon-Fri).
"""

import pandas as pd
import numpy as np
import argparse
from datetime import datetime, timedelta

def generate_realistic_stock_data(n_rows=1000, seed=42):
    """Generate realistic synthetic stock dataset with proper trading days."""
    np.random.seed(seed)
    
    # Generate business days only (Monday-Friday)
    end_date = datetime.now().replace(hour=16, minute=0, second=0, microsecond=0)
    # Go back enough days to get n_rows business days
    dates = pd.bdate_range(end=end_date, periods=n_rows, freq='B')
    
    # Use realistic market hours (9:30 AM - 4:00 PM)
    market_times = []
    for _ in range(n_rows):
        hour = np.random.randint(9, 16)
        minute = np.random.randint(0, 60)
        second = np.random.randint(0, 60)
        market_times.append(f"{hour:02d}:{minute:02d}:{second:02d}")
    
    data = {
        'date': dates,
        'time': market_times,
        'open_price': np.random.uniform(50, 500, n_rows).round(2),
        'volume': np.random.randint(500000, 50000000, n_rows),
        'volatility_30d': np.random.uniform(0.1, 2.5, n_rows).round(2),
        'pe_ratio': np.random.uniform(5, 100, n_rows).round(1),
        'market_cap_billions': np.random.uniform(1, 2000, n_rows).round(1),
    }
    
    # Generate realistic daily price movements (usually small)
    daily_change_pct = np.random.normal(0, 1.5, n_rows)  # 1.5% typical daily vol
    
    # Clip extreme movements to +/-10%
    daily_change_pct = np.clip(daily_change_pct, -10, 10)
    
    data['close_price'] = (data['open_price'] * (1 + daily_change_pct / 100)).round(2)
    
    # Ensure day_high >= max(open, close) and day_low <= min(open, close)
    intraday_range = np.random.uniform(0.5, 3.0, n_rows)  # Typical intraday range
    data['day_high'] = np.maximum(data['open_price'], data['close_price']) + \
                       np.random.uniform(0.1, intraday_range, n_rows)
    data['day_low'] = np.minimum(data['open_price'], data['close_price']) - \
                      np.random.uniform(0.1, intraday_range, n_rows)
    
    # Round and ensure no negative prices
    data['day_high'] = data['day_high'].round(2)
    data['day_low'] = np.clip(data['day_low'].round(2), 0.01, None)
    
    # Generate remaining features
    data['rsi_14'] = np.random.uniform(30, 70, n_rows).round(1)  # RSI typically in this range
    data['moving_avg_20'] = (data['open_price'] * np.random.uniform(0.95, 1.05, n_rows)).round(2)
    data['moving_avg_50'] = (data['open_price'] * np.random.uniform(0.90, 1.10, n_rows)).round(2)
    data['volume_moving_avg_20'] = (data['volume'] * np.random.uniform(0.5, 1.5, n_rows)).astype(int)
    
    # Categorical features
    sectors = ['Technology', 'Healthcare', 'Finance', 'Energy', 'Consumer', 
               'Industrial', 'Materials', 'Utilities', 'Real Estate']
    market_conditions = ['Bull', 'Bear', 'Volatile', 'Stable']
    
    data['sector'] = np.random.choice(sectors, n_rows, 
                                      p=[0.25, 0.15, 0.15, 0.10, 0.10, 
                                         0.08, 0.08, 0.05, 0.04])
    data['market_condition'] = np.random.choice(market_conditions, n_rows, 
                                                p=[0.4, 0.2, 0.25, 0.15])
    
    # Create DataFrame first
    df = pd.DataFrame(data)
    
    # Extract time-based features (now using Series.dt accessor)
    df['day_of_week'] = df['date'].dt.day_name()
    df['month'] = df['date'].dt.month_name()
    df['quarter'] = df['date'].dt.quarter
    
    # Create targets
    df['price_change_pct'] = ((df['close_price'] - df['open_price']) / 
                               df['open_price'] * 100).round(2)
    df['price_up'] = (df['close_price'] > df['open_price']).astype(int)
    
    # Add realistic correlations
    high_volume = df['volume'] > df['volume_moving_avg_20']
    df.loc[high_volume, 'volatility_30d'] *= 0.8
    
    tech_mask = df['sector'] == 'Technology'
    df.loc[tech_mask, 'volatility_30d'] *= 1.3
    
    # Market condition influences
    bull_mask = df['market_condition'] == 'Bull'
    bear_mask = df['market_condition'] == 'Bear'
    
    # Slightly adjust probabilities based on market conditions
    df.loc[bull_mask, 'price_up'] = np.random.choice(
        [0, 1], size=bull_mask.sum(), p=[0.3, 0.7]
    )
    df.loc[bear_mask, 'price_up'] = np.random.choice(
        [0, 1], size=bear_mask.sum(), p=[0.7, 0.3]
    )
    
    # Ensure price relationships are logical
    df['day_high'] = np.maximum(df['day_high'], df[['open_price', 'close_price']].max(axis=1))
    df['day_low'] = np.minimum(df['day_low'], df[['open_price', 'close_price']].min(axis=1))
    
    columns = [
        'date', 'time', 'open_price', 'volume', 'volatility_30d', 'pe_ratio',
        'market_cap_billions', 'day_high', 'day_low', 'rsi_14',
        'moving_avg_20', 'moving_avg_50', 'volume_moving_avg_20',
        'sector', 'market_condition', 'day_of_week', 'month', 'quarter',
        'price_change_pct', 'price_up'
    ]
    
    return df[columns]

def main():
    parser = argparse.ArgumentParser(description='Generate realistic synthetic stock data')
    parser.add_argument('-o', '--output', default='stock_data_realistic.csv',
                        help='Output CSV file path (default: stock_data_realistic.csv)')
    parser.add_argument('-n', '--rows', type=int, default=1000,
                        help='Number of rows to generate (default: 1000)')
    parser.add_argument('-s', '--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    print(f"Generating {args.rows} rows of realistic stock data...")
    df = generate_realistic_stock_data(args.rows, args.seed)
    
    print(f"Saving to {args.output}...")
    df.to_csv(args.output, index=False)
    
    print(f"\nDataset Summary:")
    print(f"Rows: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Price change range: {df['price_change_pct'].min():.2f}% to {df['price_change_pct'].max():.2f}%")
    
    print(f"\nTarget distribution:")
    print(df['price_up'].value_counts(normalize=True))
    
    print(f"\nFirst few rows:")
    print(df.head())

if __name__ == '__main__':
    main()
