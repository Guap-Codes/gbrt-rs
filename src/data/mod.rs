//! Data handling and preprocessing for gradient boosting.
//!
//! This module provides comprehensive data structures and utilities for managing
//! datasets, feature matrices, and preprocessing pipelines. It serves as the
//! foundation for all data operations in the gradient boosting library.
//!
//! # Submodules
//!
//! - [`dataset`]: High-level dataset container with features, targets, and metadata
//! - [`feature_matrix`]: Memory-efficient feature storage and access
//! - [`preprocessing`]: Data scaling, encoding, and transformation utilities
//!
//! # Key Features
//!
//! ## Dataset Management
//! - Unified container for features, targets, and sample metadata
//! - Type-safe data access and manipulation
//! - Integration with preprocessing pipelines
//!
//! ## Feature Matrix
//! - Optimized storage for feature data
//! - Efficient row/column access patterns
//! - Support for sparse and dense representations
//!
//! ## Preprocessing
//! - Standard scaling (zero mean, unit variance)
//! - Min-max scaling
//! - Categorical encoding
//! - Automated preprocessing pipelines

pub mod dataset;
pub mod feature_matrix;
pub mod preprocessing;

// Dataset management
pub use dataset::{
    // High-level dataset container with features, targets, and metadata.
    Dataset
};

// Feature matrix
pub use feature_matrix::{
    // Memory-efficient feature storage with optimized access patterns.
    FeatureMatrix, 
    // Errors from feature matrix operations.
    FeatureMatrixError
};

// Preprocessing
pub use preprocessing::{
    // Trait for data scaling transformations.
    Scaler, 
    // Standard scaling (zero mean, unit variance).
    StandardScaler, 
    // Min-max scaling to [0, 1] range.
    MinMaxScaler, 
    // Encode categorical features to numeric representations.
    CategoricalEncoder,
    // Automatically detect categorical columns in data. 
    detect_categorical_columns, 
    // Automated preprocessing pipeline builder.
    DataPreprocessor, 
    // Errors from preprocessing operations.
    PreprocessingError
};

/// Unified error type for all data-related operations.
///
/// This enum aggregates errors from all data submodules, providing a single
/// error type for data loading, preprocessing, validation, and access operations.
///
/// # Error Variants
///
/// - `FeatureMatrixError`: Invalid feature matrix operations (index out of bounds, etc.)
/// - `InvalidShape`: Data dimensions don't match expectations
/// - `CsvError`: CSV parsing failure
/// - `IoError`: File system or I/O operation failure
/// - `SerializationError`: JSON serialization/deserialization failure
/// - `InvalidTargets`: Target values are invalid for the task
/// - `PreprocessingError**: Data transformation or scaling failed
/// - `ValidationError`: Data validation checks failed
///
#[derive(thiserror::Error, Debug)]
pub enum DataError {
    /// Feature matrix operation error (index out of bounds, invalid access).
    #[error("Feature matrix error: {0}")]
    FeatureMatrixError(#[from] FeatureMatrixError),
    
    /// Data dimensions don't match expected shape.
    #[error("Invalid data shape: expected {expected}, got {got}")]
    InvalidShape { 
        /// Expected shape or dimensions.
        expected: String, 
        /// Actual shape or dimensions found.
        got: String 
    },
    
    /// CSV parsing failed.
    #[error("CSV parsing error: {0}")]
    CsvError(#[from] csv::Error),
    
    /// File system or I/O operation failed.
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
    
    /// JSON serialization or deserialization failed.
    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
    
    /// Target values are invalid for the task (e.g., wrong cardinality, non-finite).
    #[error("Invalid target values: {0}")]
    InvalidTargets(String),
    
    /// Data preprocessing or transformation failed.
    #[error("Preprocessing error: {0}")]
    PreprocessingError(String),

    /// Data validation checks failed (finite values, ranges, etc.).
    #[error("Data validation error: {0}")]
    ValidationError(String),
}

/// Result type for data operations.
///
/// This is a convenient type alias for `Result<T, DataError>`.
pub type DataResult<T> = std::result::Result<T, DataError>;

