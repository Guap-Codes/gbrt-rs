# Basic split (80% train, 20% validation)
python split_train_val.py

# Custom split ratio
python split_train_val.py --test-size 0.3

# Custom filenames
python split_train_val.py --train housing_train.csv --val housing_val.csv

# Stratified split on property type (maintains balance)
python split_train_val.py --stratify property_type

# Use with gbrt-rs
./gbrt-rs train \
  --data training.csv \
  --target price \
  --categorical-columns neighborhood,property_type,state \
  --validation validation.csv \
  --early-stopping-rounds 15 \
  --output home_model.json \
  --verbose
