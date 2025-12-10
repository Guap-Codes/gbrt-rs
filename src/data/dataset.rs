//! Dataset Management for Supervised Learning
//! 
//! This module provides the [`Dataset`] struct, which represents a supervised
//! learning dataset with features and targets. It handles:
//! 
//! - Data validation (finite values, shape consistency)
//! - Train/test splitting with shuffling
//! - Sample selection and subset creation
//! - CSV I/O operations
//! - Target variable statistics
//! 

use super::{FeatureMatrix, DataError, DataResult};
use serde::{Serialize, Deserialize};
use std::path::Path;
use ndarray::{Array1, Axis};  // Add Axis import
use rand::seq::SliceRandom;   // Add for shuffling
use crate::utils::Statistics;

/// Supervised learning dataset containing features and targets.
/// 
/// [`Dataset`] represents a complete supervised learning problem with:
/// - Feature matrix (n_samples × n_features)
/// - Target vector (n_samples)
/// - Optional name for identification
/// 
/// It provides data validation, splitting, and I/O operations.
/// 
/// # Invariants
/// 
/// - `features.n_samples() == targets.len()`
/// - All values must be finite (validated by [`validate()`])
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
/// Feature matrix of shape (n_samples, n_features)
    features: FeatureMatrix,
    /// Target vector of length n_samples
    targets: Array1<f64>,
    /// Optional dataset identifier
    name: Option<String>,}

impl Dataset {
    /// Creates a new dataset from features and targets.
    /// 
    /// Validates shape consistency and checks for non-finite values in targets.
    /// 
    /// # Parameters
    /// - `features`: Feature matrix
    /// - `targets`: Target values (must match feature samples count)
    /// 
    /// # Returns
    /// `Ok(Dataset)` if validation passes, `Err(DataError)` otherwise.
    /// 
    /// # Errors
    /// - `DataError::InvalidShape` if feature samples != target length
    /// - `DataError::InvalidTargets` if targets contain NaN or infinite values
    pub fn new(features: FeatureMatrix, targets: Vec<f64>) -> DataResult<Self> {
        if features.n_samples() != targets.len() {
            return Err(DataError::InvalidShape {
                expected: format!("{} target values", features.n_samples()),
                got: format!("{} target values", targets.len()),
            });
        }
        
        // Check for NaN or infinite values in targets
        if targets.iter().any(|&x| !x.is_finite()) {
            return Err(DataError::InvalidTargets(
                "Target values contain NaN or infinite values".to_string()
            ));
        }
        
        Ok(Dataset {
            features,
            targets: Array1::from(targets),
            name: None,
        })
    }
    
    /// Creates a new dataset with an identifier name.
    /// 
    /// Same as [`new()`] but with an additional name field for tracking.
    /// 
    /// # Parameters
    /// - `features`: Feature matrix
    /// - `targets`: Target values
    /// - `name`: Dataset identifier
    /// 
    /// # Returns
    /// `Ok(Dataset)` if validation passes.
    pub fn with_name(features: FeatureMatrix, targets: Vec<f64>, name: String) -> DataResult<Self> {
        let mut dataset = Self::new(features, targets)?;
        dataset.name = Some(name);
        Ok(dataset)
    }
    
    /// Returns the number of samples (rows) in the dataset.
    pub fn n_samples(&self) -> usize {
        self.features.n_samples()
    }
    
    /// Returns the number of features (columns) in the dataset.
    pub fn n_features(&self) -> usize {
        self.features.n_features()
    }
    
   /// Returns a reference to the feature matrix.
    pub fn features(&self) -> &FeatureMatrix {
        &self.features
    }
    
    /// Returns a reference to the target array.
    pub fn targets(&self) -> &Array1<f64> {
        &self.targets
    }
    
    /// Returns the dataset name if set.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    
    /// Sets or updates the dataset name.
    pub fn set_name(&mut self, name: String) {
        self.name = Some(name);
    }
    
    /// Retrieves a specific sample with its target value.
    /// 
    /// # Parameters
    /// - `index`: Sample index (0-based)
    /// 
    /// # Returns
    /// Tuple of (feature_values, target_value)
    /// 
    /// # Errors
    /// - `DataError::InvalidShape` if index >= n_samples()
    pub fn get_sample(&self, index: usize) -> DataResult<(ndarray::ArrayView1<'_, f64>, f64)> {
        if index >= self.n_samples() {
            return Err(DataError::InvalidShape {
                expected: format!("index < {}", self.n_samples()),
                got: format!("index = {}", index),
            });
        }
        
        let features = self.features.get_sample(index)?;
        let target = self.targets[index];
        
        Ok((features, target))
    }
    
    /// Splits the dataset into training and testing sets.
    /// 
    /// # Parameters
    /// - `test_ratio`: Fraction of samples to use for testing (0.0 to 1.0)
    /// - `shuffle`: Whether to randomize sample order before splitting
    /// 
    /// # Returns
    /// Tuple of (train_dataset, test_dataset)
    /// 
    /// # Errors
    /// - `DataError::PreprocessingError` if test_ratio not in [0, 1]
    /// - `DataError::PreprocessingError` if results in empty train or test set
    pub fn train_test_split(&self, test_ratio: f64, shuffle: bool) -> DataResult<(Dataset, Dataset)> {
        if !(0.0..=1.0).contains(&test_ratio) {
            return Err(DataError::PreprocessingError(
                format!("Test ratio must be between 0.0 and 1.0, got {}", test_ratio)
            ));
        }
        
        let n_test_samples = (self.n_samples() as f64 * test_ratio).round() as usize;
        let n_train_samples = self.n_samples() - n_test_samples;
        
        if n_test_samples == 0 || n_train_samples == 0 {
            return Err(DataError::PreprocessingError(
                "Insufficient samples for the given test ratio".to_string()
            ));
        }
        
        let mut indices: Vec<usize> = (0..self.n_samples()).collect();
        
        if shuffle {
            use rand::seq::SliceRandom;
            use rand::thread_rng;
            indices.shuffle(&mut thread_rng());
        }
        
        let train_indices = &indices[..n_train_samples];
        let test_indices = &indices[n_train_samples..];
        
        let train_dataset = self.select_samples(train_indices)?;
        let test_dataset = self.select_samples(test_indices)?;
        
        Ok((train_dataset, test_dataset))
    }
    
    /// Creates a new dataset with specific samples selected.
    /// 
    /// # Parameters
    /// - `indices`: Vector of sample indices to include (duplicates allowed)
    /// 
    /// # Returns
    /// New dataset containing only the selected samples
    /// 
    /// # Errors
    /// - `DataError::InvalidShape` if indices is empty
    /// - `DataError::InvalidShape` if any index >= n_samples()
    pub fn select_samples(&self, indices: &[usize]) -> DataResult<Dataset> {
        if indices.is_empty() {
            return Err(DataError::InvalidShape {
                expected: "at least 1 sample".to_string(),
                got: "0 samples".to_string(),
            });
        }
        
        // Validate indices
        for &idx in indices {
            if idx >= self.n_samples() {
                return Err(DataError::InvalidShape {
                    expected: format!("indices < {}", self.n_samples()),
                    got: format!("index = {}", idx),
                });
            }
        }
        
        // Create new feature matrix with selected samples
        let mut selected_data = Vec::new();
        for &idx in indices {
            let row = self.features.get_sample(idx)?;
            selected_data.push(row.to_owned());
        }
        
        let data = ndarray::stack(
            Axis(0),
            &selected_data.iter().map(|v| v.view()).collect::<Vec<_>>()
        ).map_err(|_| DataError::InvalidShape {
            expected: format!("valid indices"),
            got: format!("{} indices", indices.len()),
        })?;
        
        let features = FeatureMatrix::new(data)?;
        
        // Create new targets
        let targets: Vec<f64> = indices.iter().map(|&idx| self.targets[idx]).collect();
        
        Dataset::new(features, targets)
    }

    /// Computes statistics for the target variable.
    /// 
    /// Provides mean, variance, min, and max of targets.
    /// 
    /// # Returns
    /// [`TargetStats`] struct with computed statistics
    pub fn target_stats(&self) -> TargetStats {
        let mean = self.targets.mean().unwrap_or(0.0);

        let variance = self.targets.variance().ok().unwrap_or(0.0);

        let min = self.targets.fold(f64::INFINITY, |a, &b| a.min(b));
        let max = self.targets.fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        TargetStats { mean, variance, min, max }
    }

    /// Loads a dataset from a CSV file (assumes last column is target).
    /// 
    /// # Parameters
    /// - `path`: Path to CSV file with headers
    /// 
    /// # Returns
    /// Dataset with features and targets separated
    /// 
    /// # Errors
    /// - `DataError::IOError` if file cannot be read
    /// - `DataError::InvalidTargets` if target column cannot be parsed
    /// - `DataError::InvalidShape` if CSV is malformed
    /// 
    /// # CSV Format
    /// - First row: header names
    /// - Subsequent rows: feature_1, feature_2, ..., target
    /// - Last column is automatically treated as target
    pub fn from_csv<P: AsRef<Path>>(path: P) -> DataResult<Self> {
        let features = FeatureMatrix::from_csv(&path)?;
        let (n_samples, n_features) = features.shape();
        
        // Read CSV again to extract targets (last column)
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_path(path)?;
        
        let mut targets = Vec::with_capacity(n_samples);
        
        for result in reader.records() {
            let record = result?;
            if let Some(last_field) = record.iter().last() {
                let target: f64 = last_field.parse()
                    .map_err(|_| DataError::InvalidTargets(
                        format!("Invalid target value: {}", last_field)
                    ))?;
                targets.push(target);
            }
        }
        
        // Remove target column from features
        let feature_data = features.data().slice(ndarray::s![.., 0..n_features-1]).to_owned();
        let feature_names = features.feature_names()[0..n_features-1].to_vec();
        
        let features = FeatureMatrix::with_feature_names(feature_data, feature_names)?;
        
        Dataset::new(features, targets)
    }

    /// Validates that all values in the dataset are finite (no NaN/inf).
    /// 
    /// Checks both features and targets for non-finite values that could
    /// cause training instability or NaN loss values.
    /// 
    /// # Returns
    /// `Ok(())` if all values are finite
    /// 
    /// # Errors
    /// - `DataError::ValidationError` with location details if non-finite value found
    pub fn validate(&self) -> DataResult<()> {
        // Check features
        for i in 0..self.n_samples() {
            let sample = self.get_sample(i)?;
            let features = sample.0;

            for (j, &val) in features.iter().enumerate() {
                if !val.is_finite() {
                    return Err(DataError::ValidationError(
                        format!("Non-finite feature value at sample {}, feature {}: {}", i, j, val)
                    ));
                }
            }
        }

        // Check targets
        for (i, &target) in self.targets().iter().enumerate() {
            if !target.is_finite() {
                return Err(DataError::ValidationError(
                    format!("Non-finite target value at sample {}: {}", i, target)
                ));
            }
        }

        Ok(())
    }
    
    /// Saves the dataset to a CSV file.
    ///
    /// Writes headers, features, and targets in a format that can be
    /// loaded back with [`from_csv()`].
    ///
    /// # Parameters
    /// - `path`: Output CSV file path
    ///
    /// # Returns
    /// `Ok(())` on successful write
    ///
    /// # Errors
    /// - `DataError::IOError` if file cannot be written
    ///
    /// # CSV Format
    /// - First row: feature_names_1, feature_names_2, ..., "target"
    /// - Subsequent rows: feature values, target value
    pub fn to_csv<P: AsRef<Path>>(&self, path: P) -> DataResult<()> {
        let mut writer = csv::WriterBuilder::new()
            .has_headers(true)
            .from_path(path)?;
            
        // Write headers (feature names + "target")
        let mut headers = self.features.feature_names().to_vec();
        headers.push("target".to_string());
        writer.write_record(&headers)?;
        
        // Write data rows
        for i in 0..self.n_samples() {
            let sample = self.features.get_sample(i)?;
            let target = self.targets[i];
            
            let mut record: Vec<String> = sample
                .iter()
                .map(|x| x.to_string())
                .collect();
            record.push(target.to_string());
            
            writer.write_record(&record)?;
        }
        
        writer.flush()?;
        Ok(())
    }
}

/// Statistics summary for the target variable.
/// 
/// Contains common descriptive statistics computed from target values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetStats {
    /// Mean (average) value
    pub mean: f64,
    /// Variance (squared standard deviation)
    pub variance: f64,
    /// Minimum value
    pub min: f64,
    /// Maximum value
    pub max: f64,}

impl TargetStats {
    /// Computes standard deviation from variance.
    ///
    /// Returns `0.0` if variance is negative (should not occur normally).
    pub fn std_dev(&self) -> f64 {
        self.variance.sqrt()
    }
}

