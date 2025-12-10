//! Decision tree implementations for gradient boosting.
//!
//! This module provides the complete decision tree infrastructure for gradient boosting,
//! including tree structures, split finding algorithms, split criteria, and recursive
//! tree construction. Trees built by this module are specifically designed to fit
//! **gradients and hessians** rather than raw target values, enabling second-order
//! optimization.
//!
//! # Architecture
//!
//! The tree module follows a modular design with clear separation of concerns:
//!
//! - [`types`]: Core tree data structures (`Tree`, `TreeNode`)
//! - [`decision_tree`]: High-level decision tree interface
//! - [`node`]: Tree construction logic (`TreeBuilder`)
//! - [`splitter`]: Split finding algorithms (`BestSplitter`)
//! - [`criterion`]: Split quality evaluation (`MSECriterion`, `FriedmanMSECriterion`)
//!
//! # Key Components
//!
//! - [`DecisionTree`]: Main entry point for building trees in boosting
//! - [`TreeBuilder`]: Recursive tree construction with pluggable components
//! - [`BestSplitter`]: Exhaustive split search with histogram approximation
//! - [`MSECriterion`]: Basic MSE split criterion with L2 regularization
//! - [`FriedmanMSECriterion`]: Enhanced criterion with L1/L2 regularization (XGBoost-style)
//!
//! # Tree Structure
//!
//! Trees are immutable after construction and store comprehensive statistics
//! at each node for diagnostics and feature importance calculation.


mod types;
mod decision_tree;
mod node;
mod splitter;
mod criterion;

/// Core tree data structures
pub use types::{
    // Complete decision tree with metadata and prediction methods.
    Tree, 
    // Recursive enum representing internal splits or leaf nodes.
    TreeNode
};

/// High-level tree interface
pub use decision_tree::{
    // User-facing decision tree builder for gradient boosting.
    DecisionTree
};

/// Tree construction
pub use node::{
    // Flexible tree builder with pluggable splitters and criteria.
    TreeBuilder
};

/// Split finding
pub use splitter::{
    // Trait for pluggable split-finding algorithms.
    Splitter, 
    // Default exhaustive split finder with histogram approximation.
    BestSplitter, 
    // Candidate split with precomputed statistics.
    SplitCandidate, 
    // Errors from split finding operations.
    SplitterError
};

/// Split criteria
pub use criterion::{
    // Trait for evaluating split quality (gain calculation).
    SplitCriterion, 
    // Basic MSE criterion with L2 regularization.
    MSECriterion, 
    // Enhanced MSE criterion with L1/L2 regularization and gamma pruning.
    FriedmanMSECriterion, 
    // Factory function for creating criteria from string names.
    create_criterion, 
    // Errors from criterion computation.
    CriterionError
};


/// Errors that can occur during tree construction and manipulation.
///
/// This enum aggregates errors from all tree-related submodules, providing
/// a unified error type for tree operations. It uses the `#[from]` attribute
/// to enable automatic conversion from submodule-specific errors.
///
/// # Error Variants
///
/// - `SplitterError`: Failed to find optimal split (e.g., insufficient samples)
/// - `CriterionError`: Error computing split gain or leaf values
/// - `DataError`: Invalid training data structure
/// - `FeatureMatrixError`: Problem accessing feature values
/// - `BuildingError`: General tree construction failure
/// - `ConfigError`: Invalid tree configuration
///
/// # Conversions
///
/// `TreeError` can be converted to `CoreError` for integration with the
/// main boosting pipeline.
#[derive(thiserror::Error, Debug)]
pub enum TreeError {
    // Split finding failed (e.g., no valid splits, insufficient samples).
    #[error("Splitter error: {0}")]
    SplitterError(#[from] SplitterError),
    
    // Split criterion computation failed (e.g., numerical instability).
    #[error("Criterion error: {0}")]
    CriterionError(#[from] CriterionError),
    
    // Training data is invalid or corrupted.
    #[error("Data error: {0}")]
    DataError(#[from] crate::data::DataError),
    
    // Feature matrix access error (e.g., index out of bounds).
    #[error("Feature matrix error: {0}")]
    FeatureMatrixError(#[from] crate::data::FeatureMatrixError),

    // General tree construction failure.
    #[error("Tree building error: {0}")]
    BuildingError(String),
    
    // Invalid tree hyperparameters or configuration.
    #[error("Invalid tree configuration: {0}")]
    ConfigError(String),
}

/// Result type for tree operations.
///
/// This is a convenient type alias for `Result<T, TreeError>`.
pub type TreeResult<T> = std::result::Result<T, TreeError>;

/// Conversion from tree errors to core library errors.
///
/// This `From` implementation enables seamless error propagation from
/// tree construction up to the main [`crate::core::CoreError`] type used
/// by the gradient booster.
///
/// All tree errors are converted to `CoreError::TrainingError` with a
/// descriptive message.
impl From<TreeError> for crate::core::CoreError {
    fn from(err: TreeError) -> Self {
        crate::core::CoreError::TrainingError(err.to_string())
    }
}

 
