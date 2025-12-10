//! Regression Objectives for Gradient Boosting
//! 
//! This module provides objective functions for regression tasks where the
//! target variable is continuous. Each objective defines a loss function,
//! its gradient, Hessian, and initial prediction strategy.
//! 
//! # Supported Objectives
//! 
//! - **[`MSEObjective`]**: Mean Squared Error - standard regression loss
//! - **[`MAEObjective`]**: Mean Absolute Error - robust to outliers
//! - **[`HuberObjective`]**: Huber loss - combines MSE and MAE advantages
//! 
//! # Mathematical Background
//! 
//! In gradient boosting, objectives serve two purposes:
//! 1. Measure prediction quality (loss function)
//! 2. Provide gradient signals for boosting (first and second derivatives)
//! 
//! The general form is:
//! - **Loss**: L(y, ŷ) measures error magnitude
//! - **Gradient**: ∂L/∂ŷ gives direction for improvement
//! - **Hessian**: ∂²L/∂ŷ² provides curvature information
//! - **Initial**: Starting prediction before boosting
//! 
//! # Quantile Regression
//! 
//! All regression objectives support quantile loss via the [`RegressionObjective`]
//! trait, enabling prediction of conditional quantiles (e.g., median, 90th percentile).

use super::{Objective, ObjectiveError, ObjectiveResult, ObjectiveConfig};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Extended trait for regression objectives with quantile support.
/// 
/// This trait adds quantile loss computation to the base [`Objective`] trait,
/// enabling quantile regression for any percentile.
pub trait RegressionObjective: Objective {
    /// Computes quantile loss for quantile regression.
    /// 
    /// # Formula
    /// 
    /// For quantile α and residual r = y - ŷ:
    /// 
    /// ```text
    /// L = α·max(r, 0) + (1-α)·max(-r, 0)
    /// ```
    /// 
    /// # Parameters
    /// - `y_true`: True target values
    /// - `y_pred`: Predicted values
    /// - `alpha`: Quantile to target (0.5 = median, 0.9 = 90th percentile)
    /// 
    /// # Returns
    /// Average quantile loss across all samples
    fn quantile_loss(&self, y_true: &[f64], y_pred: &[f64], alpha: f64) -> ObjectiveResult<f64>;
}

/// Mean Squared Error objective for regression.
/// 
/// # Formula
/// 
/// Loss: `L(y, ŷ) = (y - ŷ)²`
/// 
/// Gradient: `∂L/∂ŷ = 2(ŷ - y)`
/// 
/// Hessian: `∂²L/∂ŷ² = 2` (constant)
/// 
/// # When to Use
/// 
/// - Default choice for regression
/// - When errors are normally distributed
/// - When outliers are not a major concern
/// - When you need smooth, differentiable loss
/// 
/// # Characteristics
/// 
/// - Sensitive to outliers (error grows quadratically)
/// - Constant Hessian makes optimization well-conditioned
/// - Initial prediction is the mean of targets
/// - Simple gradient: residual multiplied by 2
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MSEObjective;

impl MSEObjective {
    /// Creates a new MSE objective.
    pub fn new() -> Self {
        Self
    }
}

impl Default for MSEObjective {
    fn default() -> Self {
        Self::new()
    }
}

impl Objective for MSEObjective {
    /// Computes mean squared error.
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<f64> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty input data".to_string()));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| (y - y_hat).powi(2))
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
    
    /// Computes gradient of MSE: 2(ŷ - y)
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        Ok(y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| 2.0 * (y_hat - y))
            .collect())
    }
    
    /// Computes Hessian: constant 2.0 for all samples
    fn hessian(&self, _y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        Ok(vec![2.0; y_pred.len()])
    }
    
    /// Computes gradient and Hessian in one pass for efficiency.
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<(Vec<f64>, Vec<f64>)> {
        let gradient = self.gradient(y_true, y_pred)?;
        let hessian = vec![2.0; y_pred.len()];
        Ok((gradient, hessian))
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec() // No transformation for regression
    }
    
    fn name(&self) -> &str {
        "mse"
    }
    
    fn is_regression(&self) -> bool {
        true
    }
    
    fn is_classification(&self) -> bool {
        false
    }
    
    /// Initial prediction is the mean of target values.
    fn initial_prediction(&self, y_true: &[f64]) -> ObjectiveResult<f64> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        Ok(y_true.iter().sum::<f64>() / y_true.len() as f64)
    }

    /// Validates that targets are finite numbers.
    fn validate_targets(&self, y_true: &[f64]) -> ObjectiveResult<()> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        
        if y_true.iter().any(|&y| !y.is_finite()) {
            return Err(ObjectiveError::InvalidInput(
                "Target values contain NaN or infinite values".to_string()
            ));
        }
        
        Ok(())
    }
}

impl RegressionObjective for MSEObjective {
    /// Computes quantile loss for quantile regression.
    /// 
    /// For alpha=0.5, this is equivalent to MAE (median regression).
    fn quantile_loss(&self, y_true: &[f64], y_pred: &[f64], alpha: f64) -> ObjectiveResult<f64> {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(ObjectiveError::InvalidInput(
                format!("Alpha must be between 0 and 1, got {}", alpha)
            ));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = y - y_hat;
                if residual >= 0.0 {
                    alpha * residual
                } else {
                    (alpha - 1.0) * residual
                }
            })
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
}

/// Mean Absolute Error objective for robust regression.
/// 
/// # Formula
/// 
/// Loss: `L(y, ŷ) = |y - ŷ|`
/// 
/// Gradient: `∂L/∂ŷ = sign(ŷ - y)` (-1 if ŷ < y, +1 if ŷ > y, undefined at 0)
/// 
/// Hessian: `∂²L/∂ŷ² = 0` (almost everywhere)
/// 
/// # When to Use
/// 
/// - When robustness to outliers is critical
/// - When errors follow Laplace distribution (heavy tails)
/// - When you want median-based predictions
/// - For quantile regression at alpha=0.5
/// 
/// # Characteristics
/// 
/// - Linear penalty for errors (not quadratic)
/// - Less sensitive to outliers than MSE
/// - Zero Hessian requires special handling (approximated as 1e-12)
/// - Initial prediction is the median of targets
/// - Gradient is constant magnitude (-1 or +1)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MAEObjective;

impl MAEObjective {
    /// Creates a new MAE objective.
    pub fn new() -> Self {
        Self
    }
}

impl Default for MAEObjective {
    fn default() -> Self {
        Self::new()
    }
}

impl Objective for MAEObjective {
    /// Computes mean absolute error.
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<f64> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty input data".to_string()));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| (y - y_hat).abs())
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
    
    /// Computes gradient: -1 if ŷ < y, +1 if ŷ > y
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        Ok(y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| if y_hat > y { 1.0 } else { -1.0 })
            .collect())
    }
    
    /// Computes Hessian: 0 almost everywhere (approximated as 1e-12 for stability)
    fn hessian(&self, _y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        // MAE has zero second derivative almost everywhere
        // Use a small constant for numerical stability
        Ok(vec![1e-12; y_pred.len()])
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec()
    }
    
    fn name(&self) -> &str {
        "mae"
    }
    
    fn is_regression(&self) -> bool {
        true
    }
    
    fn is_classification(&self) -> bool {
        false
    }
    
    /// Initial prediction is the median of target values.
    fn initial_prediction(&self, y_true: &[f64]) -> ObjectiveResult<f64> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        
        let mut sorted = y_true.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(sorted[sorted.len() / 2]) // median
    }
   
    /// Validates that targets are finite.
    fn validate_targets(&self, y_true: &[f64]) -> ObjectiveResult<()> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        
        if y_true.iter().any(|&y| !y.is_finite()) {
            return Err(ObjectiveError::InvalidInput(
                "Target values contain NaN or infinite values".to_string()
            ));
        }
        
        Ok(())
    }
}

impl RegressionObjective for MAEObjective {
    /// Computes quantile loss (MAE is quantile loss at alpha=0.5).
    /// 
    /// For general alpha, computes asymmetric absolute error.
    fn quantile_loss(&self, y_true: &[f64], y_pred: &[f64], alpha: f64) -> ObjectiveResult<f64> {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(ObjectiveError::InvalidInput(
                format!("Alpha must be between 0 and 1, got {}", alpha)
            ));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = y - y_hat;
                if residual >= 0.0 {
                    alpha * residual.abs()
                } else {
                    (1.0 - alpha) * residual.abs()
                }
            })
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
}

/// Huber loss objective for robust regression with smooth gradient.
/// 
/// # Formula
/// 
/// For residual `r = y - ŷ` and delta parameter `δ`:
/// 
/// ```text
/// L(y, ŷ) = 0.5·r²                if |r| ≤ δ
/// L(y, ŷ) = δ·(|r| - 0.5·δ)      if |r| > δ
/// ```
/// 
/// Gradient: `∂L/∂ŷ = r` if `|r| ≤ δ`, else `δ·sign(r)`
/// 
/// Hessian: `∂²L/∂ŷ² = 1` if `|r| ≤ δ`, else `0` (approximated as 1e-12)
/// 
/// # When to Use
/// 
/// - When you want robustness but need smooth optimization
/// - When data has outliers but also normally distributed residuals
/// - When you want to preserve MSE-like behavior for small errors
/// - `δ` parameter controls robustness threshold
/// 
/// # Characteristics
/// 
/// - Quadratic near zero (like MSE for small errors)
/// - Linear far from zero (like MAE for large errors)
/// - Differentiable everywhere (unlike MAE)
/// - `δ` parameter is crucial: too small = too robust, too large = sensitive to outliers
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuberObjective {
    delta: f64,
}

impl HuberObjective {
    /// Creates a new Huber objective with specified delta.
    /// 
    /// # Parameters
    /// - `delta`: Threshold where loss transitions from quadratic to linear
    ///   - Typical values: 1.0 to 2.0 in units of target variable
    ///   - Smaller values = more robust to outliers
    ///   - Larger values = closer to MSE behavior
    pub fn new(delta: f64) -> Self {
        Self { delta }
    }
   
    /// Returns the delta parameter.
    pub fn delta(&self) -> f64 {
        self.delta
    }
}

impl Default for HuberObjective {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl Objective for HuberObjective {
    /// Computes Huber loss.
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<f64> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty input data".to_string()));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = (y - y_hat).abs();
                if residual <= self.delta {
                    0.5 * residual.powi(2)
                } else {
                    self.delta * (residual - 0.5 * self.delta)
                }
            })
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
    
    /// Computes gradient: residual if |residual| ≤ delta, else delta·sign(residual)
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        Ok(y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = y_hat - y;
                if residual.abs() <= self.delta {
                    residual
                } else {
                    self.delta * residual.signum()
                }
            })
            .collect())
    }
    
    /// Computes Hessian: 1.0 if |residual| ≤ delta, else 0 (approximated as 1e-12)
    fn hessian(&self, y_true: &[f64], y_pred: &[f64]) -> ObjectiveResult<Vec<f64>> {
        if y_true.len() != y_pred.len() {
            return Err(ObjectiveError::InvalidInput(
                "Targets and predictions must have the same length".to_string()
            ));
        }
        
        Ok(y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                if (y_hat - y).abs() <= self.delta {
                    1.0
                } else {
                    1e-12 // Small constant for numerical stability
                }
            })
            .collect())
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec()
    }
    
    fn name(&self) -> &str {
        "huber"
    }
    
    fn is_regression(&self) -> bool {
        true
    }
    
    fn is_classification(&self) -> bool {
        false
    }
   
    /// Initial prediction is the mean of targets.
    fn initial_prediction(&self, y_true: &[f64]) -> ObjectiveResult<f64> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        Ok(y_true.iter().sum::<f64>() / y_true.len() as f64)
    }
   
    /// Validates that targets are finite.
    fn validate_targets(&self, y_true: &[f64]) -> ObjectiveResult<()> {
        if y_true.is_empty() {
            return Err(ObjectiveError::InvalidInput("Empty targets".to_string()));
        }
        
        if y_true.iter().any(|&y| !y.is_finite()) {
            return Err(ObjectiveError::InvalidInput(
                "Target values contain NaN or infinite values".to_string()
            ));
        }
        
        Ok(())
    }
}

impl RegressionObjective for HuberObjective {
    /// Computes quantile loss for asymmetric error measurement.
    fn quantile_loss(&self, y_true: &[f64], y_pred: &[f64], alpha: f64) -> ObjectiveResult<f64> {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(ObjectiveError::InvalidInput(
                format!("Alpha must be between 0 and 1, got {}", alpha)
            ));
        }
        
        let loss: f64 = y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = y - y_hat;
                if residual >= 0.0 {
                    alpha * residual
                } else {
                    (alpha - 1.0) * residual
                }
            })
            .sum();
        
        Ok(loss / y_true.len() as f64)
    }
}

impl fmt::Display for HuberObjective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Huber(delta={})", self.delta)
    }
}


