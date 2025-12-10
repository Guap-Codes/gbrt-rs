//! Core configurations and loss functions for gradient boosting.
//!
//! This module defines the fundamental building blocks of the gradient boosting
//! library, including configuration structures for models and trees, loss function
//! abstractions, and the central error handling types used throughout the crate.
//!
//! # Submodules
//!
//! - [`config`]: Configuration structures for gradient boosters and decision trees
//! - [`loss`]: Loss function trait and implementations for optimization
//!
//! # Key Components
//!
//! The core module provides:
//!
//! - [`GBRTConfig`]: Main configuration for gradient boosting models
//! - [`LossFunction`]: Enumeration of supported loss functions
//! - [`TreeConfig`]: Configuration for individual decision trees
//! - [`Loss`] and [`GradientLoss`]: Loss function abstractions
//! - [`CoreError`]: Central error type for the library
//! - [`Result<T>`]: Convenient result type alias
//!
//! # Error Handling
//!
//! The [`CoreError`] enum serves as the primary error type for all operations
//! that can fail in the core library. It provides three main error categories:
//!
//! - Configuration errors
//! - Training errors  
//! - Prediction errors

mod config;
mod loss;

/// Re-exported configuration types for gradient boosting models.
///
/// These configurations control model behavior, tree structure, and optimization
/// parameters.
pub use config::{
    // Main configuration for gradient boosting models.
    GBRTConfig, 
    // Enumeration of supported loss functions (MSE, Log Loss, etc.).
    LossFunction, 
    // Configuration for individual decision trees (depth, leaf size, etc.).
    TreeConfig
};

/// Re-exported loss function abstractions and factory.
///
/// Loss functions define the objective that the gradient booster optimizes.
pub use loss::{
    // Core trait for loss functions.
    Loss, 
    // Trait for loss functions that provide gradients and hessians.
    GradientLoss, 
    // Factory function to create loss functions by name.
    create_loss
};

/// Central error type for the gradient boosting library.
///
/// `CoreError` represents all possible failure modes in the core library operations,
/// including configuration issues, training failures, and prediction errors.
///
/// # Variants
///
/// - [`ConfigError`](CoreError::ConfigError): Invalid model or tree configuration
/// - [`TrainingError`](CoreError::TrainingError): Failure during model training
/// - [`PredictionError`](CoreError::PredictionError): Failure during prediction
///
/// # Note
///
/// The error type uses `thiserror` for automatic `std::error::Error` implementation.
/// The `thiserror` crate must be in scope via `use thiserror::Error` or a re-export.
#[derive(thiserror::Error, Debug)]
pub enum CoreError {
    /// Invalid configuration parameter or incompatible settings.
    #[error("Invalid configuration: {0}")]
    ConfigError(String),
    
    /// Error during model training (e.g., insufficient data, numerical instability).
    #[error("Training error: {0}")]
    TrainingError(String),
    
    /// Error during prediction (e.g., mismatched feature dimensions, missing data).
    #[error("Prediction error: {0}")]
    PredictionError(String),
}

/// Convenient type alias for `Result<T, CoreError>`.
///
/// This alias is used throughout the library for operations that can fail
/// and return a `CoreError`. It provides a consistent error handling pattern
/// across the codebase.
///
pub type Result<T> = std::result::Result<T, CoreError>;

