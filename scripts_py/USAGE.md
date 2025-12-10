### Usage

## Generate housing data:

```bash

python generate_housing_data.py -o housing.csv -n 1000
```

## Generate stock data:

```bash

python generate_stock_data.py -o stocks.csv -n 1000
```

### Key Features:

* Housing Data:

    Target: price (continuous, good for regression)
    Numeric features: square footage, bedrooms, bathrooms, etc.
    Categorical: neighborhood, property_type, state
    Realistic relationships: Price correlates with features logically

* Stock Data:

    Targets: price_up (binary, for classification) and price_change_pct (continuous, for regression)
    Numeric features: prices, volume, volatility, technical indicators
    Categorical: sector, market_condition, day_of_week, month
    Realistic patterns: Different sectors have different volatilities, market conditions affect outcomes

## Both scripts include:

    Command-line arguments for flexibility
    Random seed for reproducibility
    Summary statistics
    Realistic correlations between features
    Mix of numeric and categorical columns
    No external dependencies beyond pandas/numpy
