//! Configuration Management for Gradient Boosted Regression Trees
//! 
//! This module defines the hyperparameter configurations for controlling
//! gradient boosting training and tree construction. It provides three main
//! configuration types:
//! 
//! - [`LossFunction`]: Enum defining the objective function to optimize
//! - [`TreeConfig`]: Hyperparameters for individual decision trees
//! - [`GBRTConfig`]: Main configuration for the boosting algorithm
//! 

use serde::{Deserialize, Serialize};
use std::fmt;

/// Loss functions for gradient boosting optimization.
/// 
/// Each variant defines a different objective function that the boosting
/// algorithm will minimize. The choice of loss function determines:
/// - The initial prediction
/// - Gradient and hessian calculations
/// - Final prediction transformations
/// 
/// # Mathematical Definitions
/// 
/// - **MSE**: `L(y, ŷ) = ½(y - ŷ)²` (Mean Squared Error)
/// - **MAE**: `L(y, ŷ) = |y - ŷ|` (Mean Absolute Error)
/// - **Huber**: Piecewise loss combining MSE and MAE for robustness
/// - **LogLoss**: `L(y, ŷ) = -[y·log(ŷ) + (1-y)·log(1-ŷ)]` (Binary cross-entropy)
/// 
/// # When to Use Each
/// 
/// - **MSE**: Default for regression; sensitive to outliers
/// - **MAE**: Robust regression; less sensitive to outliers
/// - **Huber**: Best of both worlds; `delta` controls robustness threshold
/// - **LogLoss**: Binary classification (0/1 targets)
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum LossFunction {
    /// Mean Squared Error for regression tasks.
    /// 
    /// Best for normally distributed residuals but sensitive to outliers.
    /// Default choice for most regression problems.
    MSE,
    
    /// Mean Absolute Error for robust regression.
    /// 
    /// Less sensitive to outliers than MSE. Optimal when errors follow
    /// Laplace distribution.
    MAE,
    
    /// Huber Loss for robust regression with tunable threshold.
    /// 
    /// Behaves like MSE for small residuals and MAE for large residuals.
    /// The `delta` parameter controls the transition point.
    /// 
    /// # Parameters
    /// - `delta`: Threshold where loss transitions from quadratic to linear.
    ///   Typical values: 1.0 to 2.0.
    Huber(f64),
    
    /// Binary Logistic Loss for classification.
    /// 
    /// Use for binary classification with targets in {0, 1}.
    /// Predictions are transformed via sigmoid function.
    LogLoss,
}

impl Default for LossFunction {
    fn default() -> Self {
        LossFunction::MSE
    }
}

impl fmt::Display for LossFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LossFunction::MSE => write!(f, "MSE"),
            LossFunction::MAE => write!(f, "MAE"),
            LossFunction::Huber(delta) => write!(f, "Huber(δ={})", delta),
            LossFunction::LogLoss => write!(f, "LogLoss"),
        }
    }
}


/// Configuration for individual decision trees in the ensemble.
/// 
/// Controls how each tree is constructed during boosting iterations.
/// These parameters help prevent overfitting and control model complexity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TreeConfig {
/// Maximum depth of each tree.
    /// 
    /// Deeper trees can capture more complex interactions but may overfit.
    /// Common values: 3-8 for gradient boosting.
    pub max_depth: usize,
    
    /// Minimum samples required to split an internal node.
    /// 
    /// Higher values create shallower trees and reduce overfitting.
    /// Must be at least 2.
    pub min_samples_split: usize,
    
    /// Minimum samples required to be at a leaf node.
    /// 
    /// Prevents small leaf nodes with insufficient data.
    /// Must be at least 1.
    pub min_samples_leaf: usize,
    
    /// Minimum impurity decrease required to split a node.
    /// 
    /// If a split doesn't improve purity by at least this amount, it's rejected.
    /// Higher values create smaller trees.
    pub min_impurity_decrease: f64,
    
    /// Maximum number of features to consider per split.
    /// 
    /// `None` uses all features. Can be set to a fraction or absolute number
    /// for feature subsampling (similar to random forests).
    pub max_features: Option<usize>,
    
    /// Whether to use random feature selection for splits.
    /// 
    /// When true, selects `max_features` randomly at each split.
    /// Adds randomness to the boosting process.
    pub use_random_splits: bool,
    
    /// L2 regularization term (lambda) for leaf weight calculation.
    /// 
    /// Higher values increase regularization, preventing overfitting.
    /// Applied to hessians during leaf weight calculation.
    pub lambda: f64,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            max_depth: 6,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            max_features: None,
            use_random_splits: false,
            lambda: 1.0,
        }
    }
}


/// Main configuration for Gradient Boosted Regression Trees.
/// 
/// This is the primary configuration struct that controls all aspects
/// of the boosting algorithm. Create instances using:
/// 
/// - [`Self::default()`] for sensible defaults
/// - [`Self::for_regression()`] for regression tasks
/// - [`Self::for_binary_classification()`] for binary classification
/// - [`Self::for_robust_regression()`] for robust regression
/// - Builder pattern methods (`.n_estimators()`, `.learning_rate()`, etc.)
/// 
/// # Validation
/// 
/// Call [`validate()`] to check parameter ranges before training.
/// Invalid parameters will cause `GradientBooster::new()` to return an error.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GBRTConfig {
    /// Number of boosting iterations (trees to train).
    /// 
    /// More iterations generally improve performance up to a point,
    /// but may overfit. Use early stopping to find optimal number.
    pub n_estimators: usize,
    
    /// Learning rate (shrinkage) applied to each tree's predictions.
    /// 
    /// Smaller values (0.01-0.1) generally require more trees but
    /// produce better generalization. Must be in (0.0, 1.0].
    pub learning_rate: f64,
    
    /// Loss function to optimize during training.
    pub loss: LossFunction,
    
    /// Fraction of samples to use per tree (stochastic boosting).
    /// 
    /// Values < 1.0 enable stochastic gradient boosting, which can
    /// improve generalization and training speed. Must be in (0.0, 1.0].
    pub subsample: f64,
    
    /// Configuration for individual decision trees.
    pub tree_config: TreeConfig,
    
    /// Early stopping patience in number of iterations.
    /// 
    /// Training stops if validation loss doesn't improve significantly
    /// for this many iterations. `None` disables early stopping.
    pub early_stopping_rounds: Option<usize>,
    
    /// Random seed for reproducible subsampling.
    /// 
    /// If set, ensures stochastic operations produce same results.
    /// `None` uses random seed from system entropy.
    pub random_seed: Option<u64>,
    
    /// Whether to perform line search for optimal step size.
    /// 
    /// When true, uses backtracking line search instead of fixed
    /// learning rate. Experimental feature.
    pub use_line_search: bool,
    
    /// Validation fraction for automatic validation set creation.
    /// 
    /// If no validation data is provided and early stopping is enabled,
    /// this fraction of training data is held out for validation.
    /// Must be in [0.0, 1.0).
    pub validation_fraction: f64,
    
    /// Tolerance for early stopping improvement detection.
    /// 
    /// Validation loss must improve by more than this relative amount
    /// to be considered significant. Prevents stopping on tiny fluctuations.
    /// Default: 0.001 (0.1% improvement required).
    pub early_stopping_tolerance: f64,
    
    /// Whether to compute feature importance during training.
    /// 
    /// When false, `feature_importance()` will return zeros.
    /// Disabling can slightly improve training speed.
    pub compute_feature_importance: bool,
}

impl Default for GBRTConfig {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            loss: LossFunction::MSE,
            subsample: 1.0,
            tree_config: TreeConfig::default(),
            early_stopping_rounds: None,
            random_seed: None,
            use_line_search: false,
            validation_fraction: 0.1,
            early_stopping_tolerance: 0.001,       // (0.1% tolerance)
            compute_feature_importance: true,
        }
    }
}

impl GBRTConfig {
    /// Validates all configuration parameters.
    /// 
    /// Checks that all parameters are within valid ranges:
    /// - `n_estimators > 0`
    /// - `learning_rate` in (0.0, 1.0]
    /// - `subsample` in (0.0, 1.0]
    /// - Tree config parameters are valid
    /// - etc.
    /// 
    /// # Returns
    /// `Ok(())` if all parameters are valid.
    /// 
    /// # Errors
    /// Returns a `String` describing the first validation failure.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_estimators == 0 {
            return Err("n_estimators must be greater than 0".to_string());
        }
        
        if self.learning_rate <= 0.0 || self.learning_rate > 1.0 {
            return Err("learning_rate must be in (0.0, 1.0]".to_string());
        }
        
        if self.subsample <= 0.0 || self.subsample > 1.0 {
            return Err("subsample must be in (0.0, 1.0]".to_string());
        }
        
        if let Some(rounds) = self.early_stopping_rounds {
            if rounds == 0 {
                return Err("early_stopping_rounds must be greater than 0".to_string());
            }
        }
        
        if self.validation_fraction < 0.0 || self.validation_fraction >= 1.0 {
            return Err("validation_fraction must be in [0.0, 1.0)".to_string());
        }
        
        // Validate tree config
        if self.tree_config.max_depth == 0 {
            return Err("max_depth must be greater than 0".to_string());
        }
        
        if self.tree_config.min_samples_split < 2 {
            return Err("min_samples_split must be at least 2".to_string());
        }
        
        if self.tree_config.min_samples_leaf < 1 {
            return Err("min_samples_leaf must be at least 1".to_string());
        }
        
        if self.tree_config.min_impurity_decrease < 0.0 {
            return Err("min_impurity_decrease must be non-negative".to_string());
        }
        
        if let Some(max_features) = self.tree_config.max_features {
            if max_features == 0 {
                return Err("max_features must be greater than 0".to_string());
            }
        }
        
        Ok(())
    }
    
    /// Creates a configuration for regression with MSE loss.
    pub fn for_regression() -> Self {
        Self {
            loss: LossFunction::MSE,
            ..Self::default()
        }
    }
    
    /// Creates a configuration for robust regression with Huber loss.
    /// 
    /// # Parameters
    /// - `delta`: Robustness threshold. Smaller values make the loss
    ///   behave more like MAE. Typical range: 1.0-2.0.
    pub fn for_robust_regression(delta: f64) -> Self {
        Self {
            loss: LossFunction::Huber(delta),
            ..Self::default()
        }
    }
    
    /// Creates a configuration for binary classification with LogLoss.
    pub fn for_binary_classification() -> Self {
        Self {
            loss: LossFunction::LogLoss,
            ..Self::default()
        }
    }
    
    /// Sets the number of estimators (boosting iterations).
    /// 
    /// # Panics
    /// Will cause validation to fail if set to 0.
    pub fn n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = n_estimators;
        self
    }
    
    /// Sets the learning rate (shrinkage).
    /// 
    /// # Panics
    /// Will cause validation to fail if not in (0.0, 1.0].
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }
    
    /// Sets the subsample ratio for stochastic boosting.
    /// 
    /// # Panics
    /// Will cause validation to fail if not in (0.0, 1.0].
    pub fn subsample(mut self, subsample: f64) -> Self {
        self.subsample = subsample;
        self
    }
    
    /// Sets the maximum tree depth.
    /// 
    /// # Panics
    /// Will cause validation to fail if set to 0.
    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.tree_config.max_depth = max_depth;
        self
    }
    
    
    /// Enables early stopping with specified patience.
    /// 
    /// Training will stop if validation loss doesn't improve significantly
    /// for the given number of iterations.
    /// 
    /// # Panics
    /// Will cause validation to fail if set to 0.
    pub fn early_stopping(mut self, rounds: usize) -> Self {
        self.early_stopping_rounds = Some(rounds);
        self
    }
    
    /// Sets the random seed for reproducibility.
    pub fn random_seed(mut self, seed: u64) -> Self {
        self.random_seed = Some(seed);
        self
    }
}

