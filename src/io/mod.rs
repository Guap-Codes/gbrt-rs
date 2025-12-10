//! Input/Output operations for data loading and model persistence.
//!
//! This module provides a unified interface for all I/O operations in the gradient
//! boosting library, including loading datasets from various formats and saving/loading
//! trained models. It serves as the central hub for data ingestion and model persistence.
//!
//! # Architecture
//!
//! The module is organized into two main submodules:
//!
//! - [`data_loader`]: Dataset loading from CSV, JSON, Parquet, and custom formats
//! - [`model_io`]: Model persistence, export, and management utilities
//!
//! # Features
//!
//! ## Data Loading
//! - Multiple format support (CSV, JSON, Parquet)
//! - Flexible loading options with schema inference
//! - Built-in data splitting for train/validation sets
//! - Cross-validation split generation
//!
//! ## Model I/O
//! - Save/load models with metadata
//! - Export to interoperable formats
//! - Model file management and validation
//! - Automatic format detection


mod data_loader;
mod model_io;

/// Re-exported data loading utilities.
///
/// Provides dataset ingestion from multiple file formats with options for
/// schema inference, type conversion, and data splitting.
pub use data_loader::{
    // Main data loader interface with builder pattern.
    DataLoader, 
    // Errors from data loading operations.
    DataLoaderError, 
    // Result type for data loading.
    DataLoaderResult, 
    // Supported dataset formats (CSV, JSON, Parquet).
    DataFormat, 
    // Configuration options for data loading.
    LoadOptions,
    // Load dataset from CSV file.
    load_csv, 
    // Load dataset from JSON file.
    load_json, 
    // Load dataset from Parquet file.
    load_parquet, 
    // Auto-detect and load from any supported format.
    load_from_file, 
    // Save dataset to disk.
    save_dataset, 
    // Split dataset into train/test sets.
    split_data, 
    // Generate cross-validation folds.
    cross_validation_split
};

/// Re-exported model I/O utilities.
///
/// Provides model persistence, export/import, and file management
/// capabilities for trained gradient boosting models.
pub use model_io::{
    // Main model I/O interface with builder pattern.
    ModelIO, 
    // Errors from model I/O operations.
    ModelIOError, 
    // Result type for model I/O.
    ModelIOResult, 
    // Supported model serialization formats.
    ModelFormat, 
    // Options for saving models.
    SaveOptions, 
    // Options for loading models.
    LoadOptions as ModelLoadOptions,
    // Save model to file.
    save_model, 
    // Load model from file.
    load_model, 
    // Export model to interoperable format.
    export_model, 
    // Import model from external format.
    import_model, 
    // List saved models in directory.
    list_saved_models, 
    // Get metadata information about a saved model.
    get_model_info, 
    // Validate model file without loading.
    validate_model_file
};
