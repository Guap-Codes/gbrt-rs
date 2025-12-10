#!/bin/bash
# Save as production_test.sh
set -e

echo "=== GBRT-RS Production Pipeline Test ==="

# Create models directory if it doesn't exist
mkdir -p models

# Step 1: Train with proper validation split
echo "1. Training model..."
./gbrt-rs train \
  --data train_final.csv \
  --target price \
  --validation validation.csv \
  --categorical-columns neighborhood,property_type,state \
  --n-estimators 200 \
  --learning-rate 0.05 \
  --max-depth 7 \
  --early-stopping-rounds 20 \
  --output models/production_model \
  --verbose

# Step 2: Cross-validate
echo -e "\n2. Cross-validating..."
./gbrt-rs cross-validate \
  --data train_final.csv \
  --target price \
  --categorical-columns neighborhood,property_type,state \
  --folds 5 \
  --model-type regression

# Step 3: Evaluate on validation set
echo -e "\n3. Evaluating on validation set..."
./gbrt-rs evaluate \
  --model models/production_model/model.json \
  --data validation.csv \
  --target price

# Step 4: Generate predictions
echo -e "\n4. Generating predictions..."
./gbrt-rs predict \
  --model models/production_model/model.json \
  --data validation.csv \
  --output predictions.csv \
  --format csv

# Step 5: Analyze features
echo -e "\n5. Feature importance analysis..."
./gbrt-rs feature-importance \
  --model models/production_model/model.json \
  --top-k 8 \
  --output models/production_model/feature-importance-full.json

echo -e "\n=== Production Pipeline Complete ==="
echo -e "\n📁 Model artifacts saved in: models/production_model/"
echo "   - model.json: Trained gradient boosting model"
echo "   - feature-importance.json: Feature importance scores"
echo "   - (additional metadata files)"
