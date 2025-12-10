//! Utility modules for common operations in gradient boosting.
//!
//! This module aggregates mathematical, validation, and serialization utilities
//! used throughout the gradient boosting library. These utilities provide
//! foundational operations that support the core algorithms, data handling,
//! and model persistence.
//!
//! # Submodules
//!
//! - [`math`]: Mathematical operations for statistics and linear algebra
//! - [`validation`]: Input validation and parameter constraint checking
//! - [`serialization`]: Model persistence with metadata and versioning

mod math;
mod validation;
mod serialization;

/// Re-exported mathematical utilities.
///
/// This includes statistical functions, vector/matrix operations, activation
/// functions, and distance metrics used throughout the library.
pub use math::{
    // Errors from mathematical operations.
    MathError, 
    // Result type for math operations.
    MathResult, 
    // Statistical operations trait for numeric collections.
    Statistics, 
    // Vector mathematics trait.
    VectorMath, 
    // Matrix mathematics trait.
    MatrixMath, 
    // Compute arithmetic mean of a slice.
    compute_mean, 
    // Compute sample variance.
    compute_variance, 
    // Compute sample standard deviation.
    compute_std_dev,
    // Apply softmax activation function.
    softmax, 
    // Apply sigmoid activation function.
    sigmoid, 
    // Compute logit (inverse sigmoid).
    logit, 
    // Compute root mean square error.
    rmse, 
    // Compute L1 (Manhattan) norm.
    l1_norm, 
    // Compute L2 (Euclidean) norm.
    l2_norm, 
    // Compute Euclidean distance between vectors.
    euclidean_distance,
    // Clip values to a specified range.
    clip_values, 
    // Normalize vector to unit length.
    normalize_vector, 
    // Standardize vector to zero mean, unit variance.
    standardize_vector
};

/// Re-exported validation utilities.
///
/// This includes validators for data integrity, parameter constraints,
/// and common model hyperparameter validation.
pub use validation::{
    // Errors from validation operations.
    ValidationError, 
    // Result type for validation operations.
    ValidationResult,
    // Validator for data integrity and dimensional consistency.
    DataValidator, 
    // Validator for parameter ranges and constraints.
    ParameterValidator,
    // Validate feature matrix dimensions and feature names.
    validate_features, 
    // Validate target values for regression/classification.
    validate_targets, 
    // Validate common gradient boosting hyperparameters.
    validate_model_params,
    // Check all values are finite.
    check_finite, 
    // Check all values are positive.
    check_positive, 
    // Check all values are valid probabilities.
    check_probability,
    // Assert two slices have the same length.
    assert_same_length, 
    // Assert slice is not empty.
    assert_non_empty
};

/// Re-exported serialization utilities.
///
/// This includes model persistence with versioning, metadata tracking,
/// and support for multiple serialization formats.
pub use serialization::{
    // Errors from serialization operations.
    SerializationError, 
    // Result type for serialization operations.
    SerializationResult,
    // Enumeration of supported serialization formats.
    SerializationFormat, 
    // Main serializer with configurable format and compression.
    ModelSerializer, 
    // Model metadata including version, timestamps, and hyperparameters.
    ModelMetadata,
    // Save model to file with metadata.
    save_model, 
    // Load model from file with metadata.
    load_model, 
    // Validate model file without full deserialization.
    validate_model_file,
    // Serialize value to JSON string.
    serialize_to_json, 
    // Deserialize value from JSON string.
    deserialize_from_json,
    // Serialize value to bincode bytes.
    serialize_to_bincode, 
    // Deserialize value from bincode bytes.
    deserialize_from_bincode
};
