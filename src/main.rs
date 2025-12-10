#![allow(unused)]

//! GBRT-RS Command Line Interface
//!
//! A comprehensive command-line interface for training, evaluating, and using Gradient Boosted
//! Regression Tree models. This tool supports end-to-end machine learning workflows including
//! data loading, model training, cross-validation, prediction, and model analysis.
//!
//! # Features
//!
//! - **Training**: Train regression or classification models with extensive hyperparameter control
//! - **Evaluation**: Compute metrics (RMSE, MAE, R², Accuracy) on test data
//! - **Prediction**: Generate predictions in CSV or JSON format
//! - **Cross-Validation**: Perform k-fold cross-validation with detailed stats
//! - **Feature Analysis**: Extract and visualize feature importance
//! - **Model Inspection**: View model metadata and training history
//!
//! # Usage Examples
//!
//! ## Train a regression model
//! ```bash
//! gbrt-rs train \
//!   --data housing.csv \
//!   --target price \
//!   --model-type regression \
//!   --n-estimators 100 \
//!   --learning-rate 0.1 \
//!   --max-depth 6 \
//!   --output model.json
//! ```
//!
//! ## Train with validation split and early stopping
//! ```bash
//! gbrt-rs train \
//!   --data training.csv \
//!   --target label \
//!   --validation validation.csv \
//!   --early-stopping-rounds 10 \
//!   --early-stopping-tolerance 0.001 \
//!   --output model.json
//! ```
//!
//! ## Evaluate a trained model
//! ```bash
//! gbrt-rs evaluate \
//!   --model model.json \
//!   --data test.csv \
//!   --target price
//! ```
//!
//! ## Make predictions
//! ```bash
//! gbrt-rs predict \
//!   --model model.json \
//!   --data new_data.csv \
//!   --output predictions.csv
//! ```
//!
//! ## Cross-validation
//! ```bash
//! gbrt-rs cross-validate \
//!   --data dataset.csv \
//!   --target price_up \
//!   --model-type classification \
//!   --folds 5
//! ```
//!
//! ## Feature importance analysis
//! ```bash
//! gbrt-rs feature-importance \
//!   --model model.json \
//!   --top-k 10 \
//!   --output importance.json
//! ```

use clap::{Parser, Subcommand, ValueEnum};
use gbrt_rs::{
    GBRTModel, Dataset, FeatureMatrix, DataLoader, ModelIO, ModelMetrics,
    FeatureAnalysis, cross_validate, train_from_csv, train_with_validation_split,
    GBRTError, Result
};

use gbrt_rs::core::{GBRTConfig, TreeConfig, LossFunction};
use std::path::{Path, PathBuf};
use std::process;
use std::collections::HashMap;
use gbrt_rs::io::SaveOptions;

/// Main CLI entry point with global options and subcommands.
///
/// Supports verbose logging across all operations and multiple command modes
/// for different stages of the machine learning workflow.
#[derive(Parser)]
#[command(name = "gbrt-rs")]
#[command(about = "Gradient Boosted Regression Trees CLI", long_about = None)]
#[command(version = gbrt_rs::version())]
struct Cli {
    #[command(subcommand)]
    /// Subcommand to execute
    command: Commands,
    
    /// Enable verbose output for detailed logging
    #[arg(short, long, global = true)]
    verbose: bool,
}

/// Available CLI commands for different operations.
#[derive(Subcommand)]
enum Commands {
    /// Train a new GBRT model with configurable hyperparameters
    Train {
        /// Training data file (CSV format)
        #[arg(short, long)]
        data: PathBuf,
        
        /// Name of the target column to predict
        #[arg(short, long)]        
        target: String,
        
        /// Model type: regression or classification
        #[arg(short, long, value_enum, default_value = "regression")]
        model_type: ModelType,
        
        /// Output file path for saving the trained model
        #[arg(short, long)]
        output: Option<PathBuf>,
        
        /// Separate validation data file for early stopping
        #[arg(short = 'V', long)]
        validation: Option<PathBuf>,
        
        /// Fraction of data to use for validation (if no separate validation file)
        #[arg(long, default_value = "0.2")]
        test_split: f64,
        
        /// Number of boosting iterations/trees
        #[arg(long, default_value = "100")]
        n_estimators: usize,
        
        /// Learning rate (shrinkage) for each tree
        #[arg(long, default_value = "0.1")]
        learning_rate: f64,
        
        /// Maximum depth of each decision tree
        #[arg(long, default_value = "6")]
        max_depth: usize,
        
        /// Fraction of samples to use for each tree (subsample ratio)
        #[arg(long, default_value = "1.0")]
        subsample: f64,

        /// Number of rounds to wait before early stopping (None to disable)
        #[arg(long, default_value = "none")]
        early_stopping_rounds: Option<usize>,

        /// Minimum improvement required to continue training
        #[arg(long, default_value = "0.001")]
        early_stopping_tolerance: f64,

        /// Comma-separated list of categorical column names
        #[arg(long)]
        categorical_columns: Option<String>,  // ✅ NEW

        /// Auto-detect categorical columns (threshold: unique_values / total_samples)
        #[arg(long, default_value = "0.1")]
        categorical_threshold: f64,  // ✅ NEW

        /// Override default feature names (comma-separated)
        #[arg(long)]
        feature_names: Option<String>,
    },
    
    /// Evaluate a trained model on test data and compute metrics
    Evaluate {
        /// Path to trained model file
        #[arg(short, long)]
        model: PathBuf,
        
        /// Test data file path
        #[arg(short, long)]
        data: PathBuf,
        
        /// Name of target column in test data
        #[arg(short, long)]
        target: String,
    },
    
    /// Make predictions using a trained model
    Predict {
        /// Path to trained model file
        #[arg(short, long)]
        model: PathBuf,
        
        /// Input data file path
        #[arg(short, long)]
        data: PathBuf,
        
        /// Output file for predictions (stdout if not provided)
        #[arg(short, long)]
        output: Option<PathBuf>,
        
        /// Output format for predictions
        #[arg(long, value_enum, default_value = "csv")]
        format: OutputFormat,
    },
    
    /// Perform k-fold cross-validation
    CrossValidate {
        /// Data file path
        #[arg(short, long)]
        data: PathBuf,
        
        /// Target column name
        #[arg(short, long)]
        target: String,
        
        /// Model type for validation
        #[arg(short, long, value_enum, default_value = "regression")]
        model_type: ModelType,
        
        /// Number of cross-validation folds
        #[arg(short, long, default_value = "5")]
        folds: usize,

        /// Comma-separated list of categorical column names
        #[arg(long)]
        categorical_columns: Option<String>,

        /// Auto-detect categorical columns (threshold: unique_values / total_samples)
        #[arg(long, default_value = "0.1")]
        categorical_threshold: f64,  
    },
    
    /// Analyze and display feature importance from a trained model
    FeatureImportance {
        /// Path to trained model file
        #[arg(short, long)]
        model: PathBuf,
        
        /// Override feature names (comma-separated)
        #[arg(long)]
        feature_names: Option<String>,
        
        /// Output file for importance data
        #[arg(short, long)]
        output: Option<PathBuf>,
        
        /// Number of top features to show
        #[arg(long, default_value = "10")]
        top_k: usize,
    },
    
    /// Display detailed information about a saved model
    Info {
        /// Path to model file
        #[arg(short, long)]
        model: PathBuf,
    },
}

/// Type of machine learning task to perform.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
enum ModelType {
    /// Regression model for continuous target values
    Regression,
    /// Binary classification model for 0/1 targets
    Classification,
}

/// Output format for predictions.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
enum OutputFormat {
    /// Comma-separated values (CSV) format
    Csv,
    /// JavaScript Object Notation (JSON) format
    Json,
}

/// Main entry point for the CLI application.
///
/// Parses command-line arguments and dispatches to appropriate command handlers.
/// Handles errors gracefully with exit codes.
fn main() {
    let cli = Cli::parse();
    
    if let Err(e) = run_command(cli) {
        eprintln!("Error: {}", e);
        process::exit(1);
    }
}

/// Executes the selected CLI command.
///
/// Routes to the appropriate function based on the subcommand and handles
/// shared logic like verbose logging.
fn run_command(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Train {
            data,
            target,
            model_type,
            output,
            validation,
            test_split,
            n_estimators,
            learning_rate,
            max_depth,
            subsample,
            early_stopping_rounds,        // ✅ Add this
            early_stopping_tolerance,     // ✅ Add this
            categorical_columns,  // ✅ NEW
            categorical_threshold,
            feature_names,
        } => {
            train_model(
                &data,
                &target,
                model_type,
                output.as_deref(),
                validation.as_deref(),
                test_split,
                n_estimators,
                learning_rate,
                max_depth,
                subsample,
                early_stopping_rounds,    // ✅ Pass this
                early_stopping_tolerance, // ✅ Pass this
                categorical_columns.as_deref(),  // ✅ NEW
                categorical_threshold,  // ✅ NEW
                feature_names.as_deref(),
                cli.verbose,
            )
        }
        
        Commands::Evaluate { model, data, target } => {
            evaluate_model(&model, &data, &target, cli.verbose)
        }
        
        Commands::Predict {
            model,
            data,
            output,
            format,
        } => {
            predict(&model, &data, output.as_deref(), format, cli.verbose)
        }
        
        Commands::CrossValidate {
            data,
            target,
            model_type,
            folds,
            categorical_columns,           // ✅ NEW FIELD
            categorical_threshold,         // ✅ NEW FIELD
        } => {
            cross_validate_model(&data, &target, model_type, folds, categorical_columns.as_deref(), categorical_threshold, cli.verbose)
        }
        
        Commands::FeatureImportance {
            model,
            feature_names,
            output,
            top_k,
        } => {
            analyze_feature_importance(&model, feature_names.as_deref(), output.as_deref(), top_k, cli.verbose)
        }
        
        Commands::Info { model } => {
            show_model_info(&model, cli.verbose)
        }
    }
}

/// Validates a dataset for training/evaluation readiness.
///
/// Checks for common issues like missing values, infinite values, and consistent dimensions.
fn validate_dataset(dataset: &Dataset) -> Result<()> {
    // ✅ Use the built-in validation method
    dataset.validate()
        .map_err(|e| GBRTError::DataError(gbrt_rs::DataError::from(e)))
}


/// Trains a GBRT model with comprehensive configuration options.
///
/// Supports multiple training modes:
/// - Training with separate validation file
/// - Training with automatic test split
/// - Training on full dataset
/// - Categorical feature auto-detection or explicit specification
/// - Early stopping with configurable patience and tolerance
///
/// # Parameters
///
/// * `data_path` - Path to training data CSV
/// * `target_column` - Name of target column
/// * `model_type` - Regression or classification
/// * `output_path` - Optional model save location
/// * `validation_path` - Optional separate validation data
/// * `test_split` - Fraction for automatic validation split (ignored if validation_path provided)
/// * `n_estimators` - Number of boosting rounds
/// * `learning_rate` - Shrinkage parameter
/// * `max_depth` - Maximum tree depth
/// * `subsample` - Sample fraction for each tree
/// * `early_stopping_rounds` - Patience before stopping
/// * `early_stopping_tolerance` - Minimum improvement required
/// * `categorical_columns` - Comma-separated categorical column names
/// * `categorical_threshold` - Auto-detection threshold (unique_ratio)
/// * `feature_names` - Override default feature names
/// * `verbose` - Enable detailed logging
fn train_model(
    data_path: &Path,
    target_column: &str,
    model_type: ModelType,
    output_path: Option<&Path>,
    validation_path: Option<&Path>,
    test_split: f64,
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    subsample: f64,
    early_stopping_rounds: Option<usize>,
    early_stopping_tolerance: f64,
    categorical_columns: Option<&str>,
    categorical_threshold: f64,
    feature_names: Option<&str>,
    verbose: bool,
) -> Result<()> {
    if verbose {
        println!("Loading training data from: {}", data_path.display());
    }

    let data_loader = DataLoader::new()?;

    // First, do a quick load to get headers and map column names to indices
    let mut temp_reader = csv::Reader::from_path(data_path)?;
    let headers: Vec<String> = temp_reader
        .headers()?
        .iter()
        .map(|s| s.to_string())
        .collect();
    
    let header_map: HashMap<_, _> = headers.iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();

    // Parse categorical column names to indices
    let categorical_indices = if let Some(col_names) = categorical_columns {
        col_names.split(',')
            .map(|s| s.trim())
            .map(|name| {
                header_map.get(name)
                    .copied()
                    .ok_or_else(|| {
                        GBRTError::ConfigError(format!(
                            "Unknown categorical column '{}'. Available columns: {:?}",
                            name, headers
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        // Auto-detect will be handled by load_csv_with_categorical
        vec![]
    };

    if verbose {
        if let Some(col_names) = categorical_columns {
            println!("Using categorical columns: {} (indices: {:?})", col_names, categorical_indices);
        } else {
            println!("Auto-detecting categorical columns (threshold: {})", categorical_threshold);
        }
    }

    // Load data with user-provided or auto-detected categorical columns
    let dataset = data_loader.load_csv_with_categorical(
        data_path,
        target_column,
        if categorical_columns.is_some() {
            Some(&categorical_indices)
        } else {
            None
        },
        categorical_threshold,
    )?;

    // Validate the properly encoded dataset
    if verbose {
        println!("Validating dataset...");
    }
    validate_dataset(&dataset)?;

    if verbose {
        println!("Dataset validation passed.");
        println!("Dataset loaded: {} samples, {} features",
                 dataset.n_samples(), dataset.n_features());
        
        // Print feature info
        let feature_names_list = dataset.features().feature_names();
        if !feature_names_list.is_empty() {
            println!("Feature names: {:?}", feature_names_list);
        }
        
        // Print some basic statistics about the dataset
        let target_stats = dataset.target_stats();
        println!("Target statistics:");
        println!("  Min: {:.4}, Max: {:.4}", target_stats.min, target_stats.max);
        println!("  Mean: {:.4}, Std: {:.4}", target_stats.mean, target_stats.std_dev());
    }

    // Configure model
    let tree_config = TreeConfig {
        max_depth: max_depth.min(6),
        min_samples_split: 2,
        min_samples_leaf: 1,
        min_impurity_decrease: 0.0,
        max_features: None,
        use_random_splits: false,
        lambda: 1.0,
    };

    let loss = match model_type {
        ModelType::Regression => LossFunction::MSE,
        ModelType::Classification => LossFunction::LogLoss,
    };

    let config = GBRTConfig {
        n_estimators,
        learning_rate,
        subsample,
        loss,
        tree_config,
        early_stopping_rounds,
        early_stopping_tolerance,
        random_seed: None,
        use_line_search: false,
        validation_fraction: 0.1,
        compute_feature_importance: true,
    };

    if verbose {
        println!("Model configuration:");
        println!("  n_estimators: {}", config.n_estimators);
        println!("  learning_rate: {:.4}", config.learning_rate);
        println!("  max_depth: {}", config.tree_config.max_depth);
        println!("  early_stopping_rounds: {:?}", config.early_stopping_rounds);
    }

    let mut model = GBRTModel::with_config(config)?;

    if verbose {
        match model_type {
            ModelType::Regression => println!("Training regression model..."),
            ModelType::Classification => println!("Training classification model..."),
        }
    }

    // ✅ Auto-set feature names from CSV headers
    let auto_feature_names = dataset.features().feature_names().to_vec();
    model.set_feature_names(auto_feature_names);
    if verbose {
        if let Some(names) = model.feature_names() {
            println!("Auto-detected feature names: {:?}", names);
        }
    }

    // Optional: Override with CLI-provided names
    if let Some(names) = feature_names {
        let names_vec: Vec<String> = names.split(',').map(|s| s.trim().to_string()).collect();
        model.set_feature_names(names_vec.clone());
        if verbose {
            println!("Overrode with CLI feature names: {:?}", names_vec);
        }
    }

    // Add before the training logic:
    if test_split > 0.0 && dataset.n_samples() < 20 {
        return Err(GBRTError::ConfigError(
            "Dataset too small for test split. Use separate validation file or full dataset training.".to_string()
        ));
    }

    // Train the model
    if verbose {
        println!("Starting model training...");
    }

    let training_result = match (validation_path, test_split) {
        (Some(val_path), _) => {
            if verbose {
                println!("Loading validation data from: {}", val_path.display());
            }
            
            // Load validation data with SAME categorical encoding
            let val_dataset = data_loader.load_csv_with_categorical(
                val_path,
                target_column,
                if categorical_columns.is_some() {
                    Some(&categorical_indices)
                } else {
                    None
                },
                categorical_threshold,
            )?;
            
            // Validate validation dataset
            if verbose {
                println!("Validating validation dataset...");
            }
            validate_dataset(&val_dataset)?;
            
            model.fit_with_validation(&dataset, &val_dataset)
        }
        (None, test_size) if test_size > 0.0 => {
            if verbose {
                println!("Splitting data for validation (test_size: {})", test_split);
            }
            let (train_data, val_data) = data_loader.split_data(&dataset, test_size, true, None)?;
            model.fit_with_validation(&train_data, &val_data)
        }
        (None, _) => {
            model.fit(&dataset)
        }
    };

    // Handle training result
    match training_result {
        Ok(()) => {
            if verbose {
                println!("Training completed successfully!");
            }
        }
        Err(e) => {
            return Err(e);
        }
    }

    if verbose {
        println!("Training completed!");
        println!("Number of trees: {}", model.n_trees());
        println!("Feature importance computed: {}", !model.feature_importance().is_empty());

        if let Some(training_state) = model.training_history() {
            if let Some(best) = training_state.best_iteration {
                println!("Best iteration: {} (out of {})", best, training_state.iterations.len());
            }
            if let Some(last_iter) = training_state.iterations.last() {
                println!("Final training loss: {:.6}", last_iter.train_loss);
                if let Some(val_loss) = last_iter.validation_loss {
                    println!("Final validation loss: {:.6}", val_loss);
                }
            }
        }
    }

    // Save the model
    if let Some(output_path) = output_path {
        if verbose {
            println!("Saving model to: {}", output_path.display());
        }

        // ✅ Save categorical information in metadata
        let mut save_options = SaveOptions::new();
        if let Some(fnames) = model.feature_names() {
            let names_str = fnames.join(",");
            save_options = save_options.add_metadata("feature_names", &names_str);
        }

        // ✅ Save categorical columns and threshold used during training
        if let Some(cat_cols) = categorical_columns {
            save_options = save_options.add_metadata("categorical_columns", cat_cols);
        }
        save_options = save_options.add_metadata("categorical_threshold", &categorical_threshold.to_string());

        let model_io = ModelIO::with_save_options(save_options);
        model_io.save_model(&model.booster(), output_path, "gbrt_model")?;
        
        if verbose {
            println!("Model saved successfully!");
        }
    }

    Ok(())
}

/// Evaluates a trained model on test data and computes performance metrics.
///
/// Loads a model and test dataset, makes predictions, and calculates metrics
/// appropriate for the model type (RMSE/MAE/R² for regression, Accuracy/AUC for classification).
fn evaluate_model(
    model_path: &Path,
    test_data_path: &Path,
    target_column: &str,
    verbose: bool,
) -> Result<()> {
    if verbose {
        println!("Loading model from: {}", model_path.display());
    }

    let model_io = ModelIO::new()?;
    let model = model_io.load_model(model_path)?;

    if verbose {
        println!("Loading test data from: {}", test_data_path.display());
    }

    let data_loader = DataLoader::new()?;

     // ✅ Load metadata to get the categorical columns used during training
    let metadata = model_io.get_model_info(model_path)?;
    let categorical_columns = metadata.parameters.get("categorical_columns")
        .map(|s| s.to_string());
    let categorical_threshold: f64 = metadata.parameters.get("categorical_threshold")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.1);

    if verbose {
        println!("Using categorical columns from model: {:?}", categorical_columns);
    }

    // Parse headers to get categorical indices (same logic as train_model)
    let mut temp_reader = csv::Reader::from_path(test_data_path)?;
    let headers: Vec<String> = temp_reader
        .headers()?
        .iter()
        .map(|s| s.to_string())
        .collect();

    let header_map: HashMap<_, _> = headers.iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();

    let categorical_indices = if let Some(ref col_names) = categorical_columns {
        col_names.split(',')
            .map(|s| s.trim())
            .map(|name| {
                header_map.get(name)
                    .copied()
                    .ok_or_else(|| {
                        GBRTError::ConfigError(format!(
                            "Unknown categorical column '{}' in evaluation data. Available columns: {:?}",
                            name, headers
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![]
    };

    // ✅ Load evaluation data with the SAME categorical encoding as training
    let test_dataset = data_loader.load_csv_with_categorical(
        test_data_path,
        target_column,
        if categorical_columns.is_some() {
            Some(&categorical_indices)
        } else {
            None
        },
        categorical_threshold,
    )?;

    if verbose {
        println!("Making predictions...");
    }

    let predictions = model.predict(test_dataset.features())?;
    let targets = test_dataset.targets();

    // Calculate metrics
    let metrics = ModelMetrics::regression_metrics(
        targets.as_slice().unwrap(),
        &predictions
    )?;

    println!("Evaluation Results:");
    println!("===================");
    println!("RMSE:  {:.6}", metrics.rmse);
    println!("MAE:   {:.6}", metrics.mae);
    println!("R²:    {:.6}", metrics.r2);
    println!("Samples: {}", test_dataset.n_samples());

    Ok(())
}

/// Generates predictions using a trained model and outputs them.
///
/// Loads a model and input data, produces predictions, and writes them to
/// a file (CSV or JSON) or stdout.
fn predict(
    model_path: &Path,
    data_path: &Path,
    output_path: Option<&Path>,
    format: OutputFormat,
    verbose: bool,
) -> Result<()> {
    if verbose {
        println!("Loading model from: {}", model_path.display());
    }
    
    let model_io = ModelIO::new()?;
    let model = model_io.load_model(model_path)?;
    
    if verbose {
        println!("Loading data from: {}", data_path.display());
    }
    
    let data_loader = DataLoader::new()?;
    let dataset = data_loader.load_csv(data_path)?;
    
    if verbose {
        println!("Making predictions...");
    }
    
    let predictions = model.predict(dataset.features())?;
    
    // Output predictions
    if let Some(output_path) = output_path {
        match format {
            OutputFormat::Csv => {
                let mut writer = csv::Writer::from_path(output_path)?;
                writer.write_record(&["prediction"])?;
                for pred in &predictions {
                    writer.write_record(&[pred.to_string()])?;
                }
                writer.flush()?;
            }
            OutputFormat::Json => {
                let json_data: Vec<serde_json::Value> = predictions
                    .iter()
                    .map(|&p| serde_json::Value::from(p))
                    .collect();
                let json_string = serde_json::to_string_pretty(&json_data)?;
                std::fs::write(output_path, json_string)?;
            }
        }
        
        if verbose {
            println!("Predictions saved to: {}", output_path.display());
        }
    } else {
        // Print to stdout
        println!("Predictions:");
        for (i, pred) in predictions.iter().enumerate() {
            println!("Sample {}: {:.6}", i, pred);
        }
    }
    
    Ok(())
}

/// Performs k-fold cross-validation on a dataset.
///
/// Splits data into k folds, trains k models, and reports performance statistics
/// including mean and standard deviation of scores.
fn cross_validate_model(
    data_path: &Path,
    target_column: &str,
    model_type: ModelType,
    folds: usize,
    categorical_columns: Option<&str>,     
    categorical_threshold: f64,            
    verbose: bool,
) -> Result<()> {
    if verbose {
        println!("Performing {}-fold cross-validation...", folds);
    }

    let objective_type = match model_type {
        ModelType::Regression => gbrt_rs::ObjectiveType::Regression,
        ModelType::Classification => gbrt_rs::ObjectiveType::BinaryClassification,
    };

    // Convert Path to &str
    let data_path_str = data_path.to_str()
        .ok_or_else(|| GBRTError::ConfigError("Invalid UTF-8 in data path".to_string()))?;

    // ✅ Pass categorical parameters to cross_validate function
    let scores = cross_validate(
        data_path_str,
        Some(target_column),
        folds,
        objective_type,
        categorical_columns,          // ✅ NEW
        categorical_threshold,        // ✅ NEW
    )?;

    println!("Cross-Validation Results ({} folds):", folds);
    println!("=================================");

    for (fold, score) in scores.iter().enumerate() {
        println!("Fold {}: R² = {:.6}", fold + 1, score);
    }

    let mean_score: f64 = scores.iter().sum::<f64>() / scores.len() as f64;
    let std_dev = (scores.iter()
        .map(|&s| (s - mean_score).powi(2))
        .sum::<f64>() / scores.len() as f64).sqrt();

    println!();
    println!("Mean R²: {:.6}", mean_score);
    println!("Std Dev: {:.6}", std_dev);

    Ok(())
}


/// Analyzes and displays feature importance from a trained model.
///
/// Extracts per-feature importance scores, displays top-k features, and optionally
/// saves the full importance data to a JSON file.
fn analyze_feature_importance(
    model_path: &Path,
    feature_names: Option<&str>,
    output_path: Option<&Path>,
    top_k: usize,
    verbose: bool,
) -> Result<()> {
    if verbose {
        println!("Loading model from: {}", model_path.display());
    }
    
    let model_io = ModelIO::new()?;
    let model = model_io.load_model(model_path)?;
    
    // ✅ Get feature names from CLI or metadata
    let names = if let Some(cli_names) = feature_names {
        cli_names.split(',').map(|s| s.trim().to_string()).collect()
    } else {
        // ✅ Load from metadata if not provided via CLI
        let metadata = model_io.get_model_info(model_path)?;
        if let Some(names_str) = metadata.parameters.get("feature_names") {
            names_str.split(',').map(|s| s.trim().to_string()).collect()
        } else {
            vec![] // Will use generated names like "feature_0"
        }
    };
    
    // Pass names to analysis (None if empty, Some if found)
    let analysis = FeatureAnalysis::from_model(&model, if names.is_empty() { None } else { Some(names) });
    
    println!("Feature Importance Analysis:");
    println!("============================");
    println!("Total features: {}", analysis.summary.n_features);
    println!("Total importance: {:.4}", analysis.summary.total_importance);
    println!();
    println!("Top {} features:", top_k.min(analysis.summary.top_features.len()));
    println!("{:<20} {:<10}", "Feature", "Importance");
    println!("{:-<20} {:-<10}", "", "");
    
    for (i, (name, importance)) in analysis.summary.top_features.iter().take(top_k).enumerate() {
        println!("{:<20} {:<10.6}", name, importance);
        if i >= top_k - 1 {
            break;
        }
    }
    
    if let Some(output_path) = output_path {
        let json_data = serde_json::to_string_pretty(&analysis.importance)?;
        std::fs::write(output_path, json_data)?;
        
        if verbose {
            println!("\nFeature importance saved to: {}", output_path.display());
        }
    }
    
    Ok(())
}

/// Displays comprehensive information about a saved model.
///
/// Shows metadata, configuration, training history, and model statistics
/// without loading the full model (for quick inspection).
fn show_model_info(model_path: &Path, verbose: bool) -> Result<()> {
    if verbose {
        println!("Loading model info from: {}", model_path.display());
    }

    let model_io = ModelIO::new()?;

    // ✅ Get metadata first (this handles directories correctly)
    let metadata = model_io.get_model_info(model_path)?;

    println!("Model Information:");
    println!("==================");
    println!("Type:          {}", metadata.model_type);
    println!("Version:       {}", metadata.version);
    println!("Features:      {}", metadata.num_features);
    println!("Trees:         {}", metadata.num_trees);
    println!("Created:       {}", metadata.created_at);
    println!("Updated:       {}", metadata.updated_at);

    if !metadata.parameters.is_empty() {
        println!("\nParameters:");
        for (key, value) in &metadata.parameters {
            println!("  {:<15} {}", key, value);
        }
    }

    // ✅ Try to load full model (optional, may fail for dirs)
    println!("\nModel State:");
    match model_io.load_model(model_path) {
        Ok(model) => {
            println!("  Trained:     {}", model.is_trained());
            println!("  Tree count:  {}", model.n_trees());

            if model.is_trained() {
                let importance = model.feature_importance();
                let non_zero_features = importance.iter().filter(|&&imp| imp > 0.0).count();
                println!("  Non-zero features: {}", non_zero_features);

                if let Some(training_state) = model.training_state() {
                    if let Some(last_iter) = training_state.iterations.last() {
                        println!("  Final loss:   {:.6}", last_iter.train_loss);
                    }
                }
            }
        }
        Err(_) => {
            println!("  (Could not load full model for additional state)");
        }
    }

    Ok(())
}

/// Extension trait for DataLoader to support configurable CSV loading.
///
/// Provides a unified interface for loading CSV files with various options,
/// including schema inference and type conversion.
trait DataLoaderExt {
    /// Load CSV file with specified options.
    fn load_csv_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        options: &gbrt_rs::DataLoadOptions,
    ) -> Result<Dataset>;
}

impl DataLoaderExt for DataLoader {
    fn load_csv_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        options: &gbrt_rs::DataLoadOptions,
    ) -> Result<Dataset> {
        self.load_csv(path).map_err(GBRTError::from)
    }
}
