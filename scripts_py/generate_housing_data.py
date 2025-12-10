#!/usr/bin/env python3
"""
Generate synthetic housing data for gradient boosting regression testing.
Creates a CSV with 1000 rows of housing features including both numeric
and categorical columns.
"""

import pandas as pd
import numpy as np
import argparse
from datetime import datetime, timedelta

def generate_housing_data(n_rows=1000, seed=42):
    """Generate synthetic housing dataset."""
    np.random.seed(seed)
    
    # Generate numeric features
    data = {
        'square_footage': np.random.randint(800, 5000, n_rows),
        'bedrooms': np.random.randint(1, 7, n_rows),
        'bathrooms': np.random.uniform(1, 4, n_rows).round(1),
        'year_built': np.random.randint(1950, 2024, n_rows),
        'lot_size_acres': np.random.uniform(0.05, 5.0, n_rows).round(2),
        'garage_spaces': np.random.randint(0, 4, n_rows),
        'distance_to_center': np.random.uniform(0.5, 25.0, n_rows).round(1),
        'crime_rate_per_1000': np.random.uniform(2, 30, n_rows).round(1),
        'school_rating': np.random.randint(1, 11, n_rows),
        'has_pool': np.random.choice([0, 1], n_rows, p=[0.8, 0.2]),
        'has_basement': np.random.choice([0, 1], n_rows, p=[0.6, 0.4]),
    }
    
    # Generate categorical features
    neighborhoods = ['Downtown', 'Suburbs', 'Rural', 'Uptown', 'Westside', 
                     'Eastside', 'Northgate', 'Southgate']
    property_types = ['Single-Family', 'Condo', 'Townhouse', 'Apartment']
    states = ['CA', 'TX', 'FL', 'NY', 'WA', 'CO', 'AZ', 'NC']
    
    data['neighborhood'] = np.random.choice(neighborhoods, n_rows)
    data['property_type'] = np.random.choice(property_types, n_rows, 
                                            p=[0.5, 0.2, 0.2, 0.1])
    data['state'] = np.random.choice(states, n_rows, 
                                     p=[0.15, 0.12, 0.10, 0.10, 0.08, 0.08, 0.08, 0.29])
    
    # Create target variable (price) with some realistic relationships
    df = pd.DataFrame(data)
    
    # Base price calculation with realistic coefficients
    base_price = (
        df['square_footage'] * 150 +  # ~$150 per sq ft
        df['bedrooms'] * 25000 +
        df['bathrooms'] * 20000 +
        df['garage_spaces'] * 15000 +
        df['has_pool'] * 30000 +
        df['has_basement'] * 20000 +
        df['school_rating'] * 15000
    )
    
    # Adjust for property type
    type_adjustments = {
        'Single-Family': 1.0,
        'Condo': 0.85,
        'Townhouse': 0.90,
        'Apartment': 0.75
    }
    base_price *= df['property_type'].map(type_adjustments)
    
    # Adjust for neighborhood (realistic multipliers)
    hood_adjustments = {
        'Downtown': 1.3,
        'Suburbs': 1.0,
        'Rural': 0.8,
        'Uptown': 1.2,
        'Westside': 1.1,
        'Eastside': 0.95,
        'Northgate': 0.9,
        'Southgate': 0.85
    }
    base_price *= df['neighborhood'].map(hood_adjustments)
    
    # Add age penalty (older houses worth less)
    base_price -= (2024 - df['year_built']) * 1000
    
    # Add random noise
    noise = np.random.normal(0, 50000, n_rows)
    df['price'] = (base_price + noise).round().astype(int)
    
    # Ensure positive prices
    df['price'] = df['price'].abs()
    
    # Reorder columns (target last)
    columns = ['square_footage', 'bedrooms', 'bathrooms', 'year_built', 
               'lot_size_acres', 'garage_spaces', 'distance_to_center',
               'crime_rate_per_1000', 'school_rating', 'has_pool', 
               'has_basement', 'neighborhood', 'property_type', 'state', 'price']
    
    return df[columns]

def main():
    parser = argparse.ArgumentParser(description='Generate synthetic housing data')
    parser.add_argument('-o', '--output', default='housing_data.csv',
                        help='Output CSV file path (default: housing_data.csv)')
    parser.add_argument('-n', '--rows', type=int, default=1000,
                        help='Number of rows to generate (default: 1000)')
    parser.add_argument('-s', '--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    print(f"Generating {args.rows} rows of housing data...")
    df = generate_housing_data(args.rows, args.seed)
    
    print(f"Saving to {args.output}...")
    df.to_csv(args.output, index=False)
    
    print(f"\nDataset Summary:")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Numeric columns: {df.select_dtypes(include=[np.number]).shape[1]}")
    print(f"Categorical columns: {df.select_dtypes(include=['object']).shape[1]}")
    print(f"\nTarget variable (price) statistics:")
    print(df['price'].describe())
    
    print(f"\nFirst few rows:")
    print(df.head())

if __name__ == '__main__':
    main()
