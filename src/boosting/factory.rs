#![allow(dead_code)]

//! Boosting Algorithm Factory
//! 
//! This module provides ergonomic APIs for creating configured [`GradientBooster`] instances.
//! It offers three construction patterns:
//! 
//! - **Static Factory Methods**: Pre-configured boosters for common scenarios
//! - **Type-Based Factory**: Convenience function matching [`BoostingType`] enum variants
//! - **Builder Pattern**: Fluent API for incremental configuration

use super::{GradientBooster, BoostingType, BoostingResult};
use crate::core::{GBRTConfig, LossFunction, TreeConfig};

/// Factory for creating pre-configured gradient boosting algorithms.
/// 
/// Provides static methods for common ML scenarios. For complex configurations,
/// consider using [`GradientBoosterBuilder`] instead.
/// 
/// All methods return a [`BoostingResult`] which is `Ok(booster)` on success
/// or `Err(BoostingError)` if configuration validation fails.
pub struct BoosterFactory;

impl BoosterFactory {
    /// Creates a gradient booster with default regression configuration.
    /// 
    /// Uses MSE loss, 100 estimators, learning rate 0.1, and max depth 6.
    /// Equivalent to calling `create_custom_booster` with regression defaults.
    /// 
    /// # Errors
    /// Returns `BoostingError` if the configuration parameters are invalid
    /// (e.g., learning_rate <= 0, n_estimators == 0).
    pub fn create_regression_booster() -> BoostingResult<GradientBooster> {
        let config = GBRTConfig::for_regression();
        GradientBooster::new(config)
    }

    /// Creates a gradient booster with default binary classification configuration.
    /// 
    /// Uses LogLoss, 100 estimators, learning rate 0.1, and max depth 6.
    /// 
    /// # Errors
    /// Returns `BoostingError` if the configuration parameters are invalid.
    pub fn create_classification_booster() -> BoostingResult<GradientBooster> {
        let config = GBRTConfig::for_binary_classification();
        GradientBooster::new(config)
    }

    /// Creates a gradient booster for robust regression using Huber loss.
    /// 
    /// # Parameters
    /// - `delta`: The threshold parameter for Huber loss. Controls sensitivity to outliers.
    ///   Smaller values make the model more robust to outliers.
    /// 
    /// # Errors
    /// Returns `BoostingError` if `delta <= 0` or other configuration parameters are invalid.
    pub fn create_robust_regression_booster(delta: f64) -> BoostingResult<GradientBooster> {
        let config = GBRTConfig::for_robust_regression(delta);
        GradientBooster::new(config)
    }

    
    /// Creates a gradient booster with fully custom configuration.
    /// 
    /// This is the most flexible factory method, allowing explicit control over
    /// all core hyperparameters. For even more control (e.g., tree-specific parameters),
    /// use [`create_custom_tree_booster`] or the builder pattern.
    /// 
    /// # Parameters
    /// - `n_estimators`: Number of boosting iterations. Must be > 0.
    /// - `learning_rate`: Step size shrinkage (0, 1]. Smaller values improve generalization.
    /// - `max_depth`: Maximum depth of individual trees. Controls model complexity.
    /// - `loss`: The loss function to optimize (MSE, LogLoss, etc.).
    /// - `subsample`: Fraction of samples to use per iteration (0, 1]. 1.0 means no subsampling.
    /// 
    /// # Errors
    /// Returns `BoostingError` if any parameter is out of valid range.
    pub fn create_custom_booster(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: usize,
        loss: LossFunction,
        subsample: f64,
    ) -> BoostingResult<GradientBooster> {
        let tree_config = TreeConfig {
            max_depth,
            ..Default::default()
        };

        let config = GBRTConfig {
            n_estimators,
            learning_rate,
            loss,
            subsample,
            tree_config,
            ..Default::default()
        };

        GradientBooster::new(config)
    }

    /// Creates a stochastic gradient booster with subsampling.
    /// 
    /// Stochastic gradient boosting samples a fraction of the training data
    /// for each iteration, which can improve generalization and training speed.
    /// Uses MSE loss by default.
    /// 
    /// # Parameters
    /// - `subsample`: Fraction of samples to use per iteration (0, 1].
    ///   Values below 1.0 enable stochastic boosting.
    /// 
    /// # Errors
    /// Returns `BoostingError` if `subsample` is not in (0, 1] or other parameters are invalid.
    pub fn create_stochastic_booster(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: usize,
        subsample: f64,
    ) -> BoostingResult<GradientBooster> {
        let tree_config = TreeConfig {
            max_depth,
            ..Default::default()
        };

        let config = GBRTConfig {
            n_estimators,
            learning_rate,
            loss: LossFunction::MSE,
            subsample,
            tree_config,
            ..Default::default()
        };

        GradientBooster::new(config)
    }

    /// Creates a gradient booster with early stopping enabled.
    /// 
    /// Early stopping monitors validation loss and halts training when
    /// performance stops improving, preventing overfitting.
    /// 
    /// # Parameters
    /// - `early_stopping_rounds`: Number of iterations with no improvement before stopping.
    ///   Must be > 0.
    /// 
    /// # Errors
    /// Returns `BoostingError` if `early_stopping_rounds` is 0 or other parameters are invalid.
    pub fn create_early_stopping_booster(
        n_estimators: usize,
        learning_rate: f64,
        max_depth: usize,
        early_stopping_rounds: usize,
    ) -> BoostingResult<GradientBooster> {
        let tree_config = TreeConfig {
            max_depth,
            ..Default::default()
        };

        let config = GBRTConfig {
            n_estimators,
            learning_rate,
            loss: LossFunction::MSE,
            subsample: 1.0,
            tree_config,
            early_stopping_rounds: Some(early_stopping_rounds),
            ..Default::default()
        };

        GradientBooster::new(config)
    }

    /// Create a booster with specific tree parameters
    /// Creates a booster with a fully custom tree configuration.
    ///
    /// Use this when you need fine-grained control over tree construction
    /// parameters beyond just `max_depth`.
    ///
    /// # Parameters
    /// - `tree_config`: [`TreeConfig`] instance with all tree-specific parameters.
    /// - `loss`: The loss function for the boosting objective.
    ///
    /// # Errors
    /// Returns `BoostingError` if the configuration fails validation.
    pub fn create_custom_tree_booster(
        n_estimators: usize,
        learning_rate: f64,
        tree_config: TreeConfig,
        loss: LossFunction,
    ) -> BoostingResult<GradientBooster> {
        let config = GBRTConfig {
            n_estimators,
            learning_rate,
            loss,
            subsample: 1.0,
            tree_config,
            ..Default::default()
        };

        GradientBooster::new(config)
    }
}

/// Convenience function to create a booster based on [`BoostingType`].
/// 
/// This function provides a simple enum-based factory interface for the two
/// most common boosting variants: standard and stochastic.
/// 
/// # Parameters
/// - `boosting_type`: Either standard or stochastic gradient boosting.
/// - `n_estimators`, `learning_rate`, `max_depth`: Core hyperparameters.
/// 
/// # Errors
/// Returns `BoostingError` if parameters are invalid.
pub fn create_booster(
    boosting_type: BoostingType,
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
) -> BoostingResult<GradientBooster> {
    match boosting_type {
        BoostingType::GradientBoosting => {
            BoosterFactory::create_custom_booster(
                n_estimators,
                learning_rate,
                max_depth,
                LossFunction::MSE,
                1.0, // no subsampling
            )
        }
        BoostingType::StochasticGradientBoosting => {
            BoosterFactory::create_stochastic_booster(
                n_estimators,
                learning_rate,
                max_depth,
                0.8, // 80% subsampling
            )
        }
    }
}

/// Builder pattern for creating gradient boosters with a fluent interface
/// Fluent builder for constructing [`GradientBooster`] instances.
/// 
/// The builder pattern provides a readable, chainable interface for
/// configuring all aspects of a gradient booster. It's ideal for scenarios
/// requiring many optional parameters.
/// 
/// # Defaults
/// All parameters are optional. Unset parameters use library defaults:
/// - `n_estimators`: 100
/// - `learning_rate`: 0.1
/// - `max_depth`: 6
/// - `loss`: `LossFunction::MSE`
/// - `subsample`: 1.0 (no subsampling)
/// - `min_samples_split`: 2
/// - `min_samples_leaf`: 1
/// - `max_features`: None (use all features)
/// - `early_stopping_rounds`: None (disabled)
/// - `lambda`: 1.0 (L2 regularization)
pub struct GradientBoosterBuilder {
    n_estimators: Option<usize>,
    learning_rate: Option<f64>,
    max_depth: Option<usize>,
    loss: Option<LossFunction>,
    subsample: Option<f64>,
    min_samples_split: Option<usize>,
    min_samples_leaf: Option<usize>,
    max_features: Option<usize>,
    early_stopping_rounds: Option<usize>,
    lambda: Option<f64>,
}

impl Default for GradientBoosterBuilder {
    fn default() -> Self {
        Self {
            n_estimators: None,
            learning_rate: None,
            max_depth: None,
            loss: None,
            subsample: None,
            min_samples_split: None,
            min_samples_leaf: None,
            max_features: None,
            early_stopping_rounds: None,
            lambda: None,
        }
    }
}

impl GradientBoosterBuilder {
    /// Creates a new builder instance with all parameters unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of boosting iterations.
    /// 
    /// # Panics
    /// Builder will return an error in `build()` if `n_estimators` is 0.
    pub fn n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = Some(n_estimators);
        self
    }

    /// Sets the learning rate (step size shrinkage).
    ///
    /// # Panics
    /// Builder will return an error in `build()` if `learning_rate <= 0`.
    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = Some(learning_rate);
        self
    }

    /// Sets the maximum depth of decision trees.
    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = Some(max_depth);
        self
    }

    /// Sets the loss function for the boosting objective.
    pub fn loss(mut self, loss: LossFunction) -> Self {
        self.loss = Some(loss);
        self
    }

    /// Sets the subsample ratio for stochastic gradient boosting.
    ///
    /// # Panics
    /// Builder will return an error in `build()` if `subsample` is not in (0, 1].
    pub fn subsample(mut self, subsample: f64) -> Self {
        self.subsample = Some(subsample);
        self
    }

    /// Sets the minimum samples required to split an internal node.
    pub fn min_samples_split(mut self, min_samples_split: usize) -> Self {
        self.min_samples_split = Some(min_samples_split);
        self
    }


    /// Sets the minimum samples required to be at a leaf node.
    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = Some(min_samples_leaf);
        self
    }

    /// Sets the maximum features to consider per split.
    pub fn max_features(mut self, max_features: usize) -> Self {
        self.max_features = Some(max_features);
        self
    }

    /// Enables early stopping with the specified patience.
    ///
    /// # Panics
    /// Builder will return an error in `build()` if `early_stopping_rounds` is 0.
    pub fn early_stopping(mut self, early_stopping_rounds: usize) -> Self {
        self.early_stopping_rounds = Some(early_stopping_rounds);
        self
    }

    /// Sets the L2 regularization parameter (lambda).
    ///
    /// Higher values increase regularization strength.
    pub fn lambda(mut self, lambda: f64) -> Self {
        self.lambda = Some(lambda);
        self
    }

    /// Builds and validates the gradient booster configuration.
    ///
    /// # Errors
    /// Returns `BoostingError` if any parameter is out of valid range:
    /// - `n_estimators == 0`
    /// - `learning_rate <= 0`
    /// - `subsample` not in (0, 1]
    /// - `early_stopping_rounds == 0` (if set)
    pub fn build(self) -> BoostingResult<GradientBooster> {
        let n_estimators = self.n_estimators.unwrap_or(100);
        let learning_rate = self.learning_rate.unwrap_or(0.1);
        let loss = self.loss.unwrap_or(LossFunction::MSE);
        let subsample = self.subsample.unwrap_or(1.0);

        let tree_config = TreeConfig {
            max_depth: self.max_depth.unwrap_or(6),
            min_samples_split: self.min_samples_split.unwrap_or(2),
            min_samples_leaf: self.min_samples_leaf.unwrap_or(1),
            max_features: self.max_features,
            lambda: self.lambda.unwrap_or(1.0),
            ..Default::default()
        };

        let config = GBRTConfig {
            n_estimators,
            learning_rate,
            loss,
            subsample,
            tree_config,
            early_stopping_rounds: self.early_stopping_rounds,
            ..Default::default()
        };

        GradientBooster::new(config)
    }
}

