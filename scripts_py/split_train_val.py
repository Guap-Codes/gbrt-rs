#!/usr/bin/env python3
"""
Split a CSV dataset into training and validation sets for GBRT-RS.

This script maintains the same column structure and categorical value distributions
in both splits, which is required for proper validation during training.
"""

import pandas as pd
import numpy as np
import argparse
from sklearn.model_selection import train_test_split

def split_train_validation(
    input_file: str,
    train_file: str = "training.csv",
    val_file: str = "validation.csv",
    test_size: float = 0.2,
    random_seed: int = 42,
    stratify: str = None
):
    """
    Split a dataset into training and validation CSV files.
    """
    
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Verify target column exists
    if 'price' not in df.columns:
        raise ValueError("Target column 'price' not found in dataset!")
    
    # Verify categorical columns exist
    categorical_cols = ['neighborhood', 'property_type', 'state']
    missing_cats = [col for col in categorical_cols if col not in df.columns]
    if missing_cats:
        print(f"Warning: Expected categorical columns {missing_cats} not found")
    
    # Perform the split
    if stratify and stratify in df.columns:
        print(f"Stratifying split on '{stratify}'...")
        train_df, val_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_seed,
            stratify=df[stratify]
        )
    else:
        print(f"Performing random split (test_size={test_size})...")
        train_df, val_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_seed
        )
    
    print(f"Training set: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Validation set: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
    
    # Verify both sets have all categorical values
    for col in categorical_cols:
        if col in df.columns:
            train_values = set(train_df[col].unique())
            val_values = set(val_df[col].unique())
            all_values = set(df[col].unique())
            
            print(f"\nCategorical column '{col}':")
            print(f"  Unique values in training: {len(train_values)}")
            print(f"  Unique values in validation: {len(val_values)}")
            if (all_values - train_values):
                print(f"  ⚠️  Missing from train: {all_values - train_values}")
            if (all_values - val_values):
                print(f"  ⚠️  Missing from val: {all_values - val_values}")
    
    # Save the splits
    print(f"\nSaving training set to {train_file}...")
    train_df.to_csv(train_file, index=False)
    
    print(f"Saving validation set to {val_file}...")
    val_df.to_csv(val_file, index=False)
    
    print("\n✅ Data split completed successfully!")
    
    # ✅ UPDATED: --output now creates a directory, not a single file
    print(f"\nTo train with validation, run:")
    print(f"  ./gbrt-rs train \\\\")
    print(f"    --data {train_file} \\\\")
    print(f"    --target price \\\\")
    print(f"    --categorical-columns neighborhood,property_type,state \\\\")
    print(f"    --validation {val_file} \\\\")
    print(f"    --early-stopping-rounds 15 \\\\")
    print(f"    --output home_model \\\\          # ✅ Creates a directory with model files")
    print(f"    --verbose")
    print(f"\n📁 This will create the directory 'home_model/' containing:")
    print(f"   - model.json (the trained model)")
    print(f"   - feature-importance.json")
    print(f"   - other metadata files")

def main():
    parser = argparse.ArgumentParser(
        description="Split dataset into training and validation sets for GBRT-RS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic split (20% validation)
  python split_train_val.py
  
  # Custom split ratio and output files
  python split_train_val.py --test-size 0.3 --train train.csv --val val.csv
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        default="housing.csv",
        help="Input CSV file (default: housing.csv)"
    )
    
    parser.add_argument(
        "--train", "-t",
        default="training.csv",
        help="Output training CSV file (default: training.csv)"
    )
    
    parser.add_argument(
        "--val", "-v",
        default="validation.csv",
        help="Output validation CSV file (default: validation.csv)"
    )
    
    parser.add_argument(
        "--test-size", "-s",
        type=float,
        default=0.2,
        help="Fraction of data for validation (0.0-1.0, default: 0.2)"
    )
    
    parser.add_argument(
        "--random-seed", "-r",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not (0.0 < args.test_size < 1.0):
        parser.error("test-size must be between 0.0 and 1.0")
    
    try:
        split_train_validation(
            input_file=args.input,
            train_file=args.train,
            val_file=args.val,
            test_size=args.test_size,
            random_seed=args.random_seed
        )
    except Exception as e:
        print(f"Error: {e}")
        exit(1)

if __name__ == "__main__":
    main()
