//! Gradient boosting algorithms and model training.
//!
//! This module implements the core gradient boosting algorithms, including
//! standard gradient boosting and stochastic gradient boosting with
//! subsampling. It provides the main training loop, model factories, and
//! training state tracking.
//!
//! # Submodules
//!
//! - [`gradient_booster`]: Core gradient boosting implementation with training loop
//! - [`factory`]: Factory functions for creating booster instances from configurations
//!
//! # Key Components
//!
//! - [`GradientBooster`]: Main gradient boosting model with training and prediction
//! - [`BoosterFactory`]: Creates booster instances from string names or configs
//! - [`BoostingType`]: Enumeration of supported boosting algorithms
//! - [`GBRTConfig`]: Model configuration (re-exported from [`crate::core`])
//!
//! # Boosting Algorithms
//!
//! This module supports two variants of gradient boosting:
//!
//! - **GradientBoosting**: Standard gradient boosting with full dataset at each iteration
//! - **StochasticGradientBoosting**: Uses row/column subsampling for regularization

mod gradient_booster;
mod factory;

// Core gradient boosting implementation
pub use gradient_booster::{
    // Main gradient boosting model with training loop and prediction.
    GradientBooster, 
    // Errors from boosting operations (training, prediction).
    BoostingError, 
    // Result type for boosting operations.
    BoostingResult, 
    // State of overall training process.
    TrainingState, 
    // State of individual boosting iteration.
    IterationState
};

// Factory for creating boosters
pub use factory::{
    // Factory for creating booster instances from string names.
    BoosterFactory, 
    // Create a booster from configuration parameters.
    create_booster
};

// Re-export GBRTConfig from core
pub use crate::core::{
    // Configuration for gradient boosting models.
    GBRTConfig
};

/// Enumeration of supported gradient boosting algorithms.
///
/// This enum defines the variants of gradient boosting implemented in the library.
/// Each variant has different training characteristics and regularization strategies.
///
/// # Variants
///
/// - [`GradientBoosting`](BoostingType::GradientBoosting): Standard algorithm using full dataset at each iteration
/// - [`StochasticGradientBoosting`](BoostingType::StochasticGradientBoosting): Uses subsampling for variance reduction
///
/// # Regularization
///
/// `StochasticGradientBoosting` provides additional regularization through:
/// - Row subsampling (bagging)
/// - Column subsampling (feature sampling)
/// - Typically results in better generalization and faster training
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoostingType {
    // Standard gradient boosting using the full dataset at each iteration.
    GradientBoosting,
    // Stochastic gradient boosting with row and column subsampling.
    StochasticGradientBoosting,
}

// Display implementation for human-readable output
impl std::fmt::Display for BoostingType {
    /// Formats the `BoostingType` as a string for display purposes.
    ///
    /// This is primarily used for logging, debugging, and serialization.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoostingType::GradientBoosting => write!(f, "GradientBoosting"),
            BoostingType::StochasticGradientBoosting => write!(f, "StochasticGradientBoosting"),
        }
    }
}

