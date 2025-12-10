//! Loss Functions for Gradient Boosting
//! 
//! This module provides the loss function implementations that drive gradient
//! boosting optimization. Each loss defines:
//! 
//! - **Loss value**: The objective being minimized
//! - **Gradient**: First derivative for gradient descent direction
//! - **Hessian**: Second derivative for Newton optimization
//! - **Transformation**: Final prediction scaling (e.g., sigmoid for classification)
//! 
//! # Gradient Boosting Context
//! 
//! In gradient boosting, each tree is fitted to the negative gradient of the loss
//! function. The first derivative provides the "residuals" to correct, while the
//! Hessian provides scaling information for optimal step sizes.
//! 
//! # Supported Loss Functions
//! 
//! - **[`MSELoss`]**: Standard regression loss, sensitive to outliers
//! - **[`MAELoss`]**: Robust regression, less sensitive to outliers  
//! - **[`HuberLoss`]**: Best of both worlds with tunable robustness
//! - **[`LogLoss`]**: Binary classification with probability calibration
//! 

use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::fmt;
use crate::core::LossFunction;

/// Core trait for loss functions in gradient boosting.
/// 
/// This trait defines the interface that all loss functions must implement.
/// Loss functions are central to gradient boosting as they determine what
/// the model optimizes and how it updates predictions.
/// 
/// # Mathematical Requirements
/// 
/// For gradient boosting, we need:
/// - `gradient`: ∂L/∂ŷ (first derivative)
/// - `hessian`: ∂²L/∂ŷ² (second derivative)  
/// - `loss`: L(y, ŷ) (the objective value itself)
/// 
/// The gradient indicates the direction of steepest improvement, while the
/// Hessian provides curvature information for optimal step sizing.
pub trait Loss: Send + Sync + fmt::Debug {
    /// Computes the loss value for given predictions and targets.
    /// 
    /// This is the objective function value that gradient boosting minimizes.
    /// 
    /// # Parameters
    /// - `y_true`: Ground truth target values
    /// - `y_pred`: Current model predictions
    /// 
    /// # Returns
    /// Scalar loss value (averaged across all samples)
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> f64;
    
    /// Computes the gradient of the loss with respect to predictions.
    /// 
    /// The gradient indicates how much each prediction needs to change to
    /// reduce the loss. Trees are fitted to these negative gradients.
    /// 
    /// # Parameters
    /// - `y_true`: Ground truth target values
    /// - `y_pred`: Current model predictions
    /// 
    /// # Returns
    /// Gradient array with same length as inputs
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64>;
    
    /// Computes the hessian (second derivative) of the loss.
    /// 
    /// The hessian provides curvature information used in Newton-style
    /// optimization within tree splitting.
    /// 
    /// # Parameters
    /// - `y_true`: Ground truth target values
    /// - `y_pred`: Current model predictions
    /// 
    /// # Returns
    /// Hessian array with same length as inputs
    fn hessian(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64>;
    
    /// Transforms raw predictions to final output space.
    /// 
    /// Used for classification (sigmoid) or other non-linear transformations.
    /// 
    /// # Parameters
    /// - `y_pred`: Raw model predictions
    /// 
    /// # Returns
    /// Transformed predictions (e.g., probabilities)
    fn transform(&self, y_pred: &[f64]) -> Vec<f64>;
    
    /// Get the name of the loss function
    fn name(&self) -> &str;
}


/// Extended trait for loss functions with efficient combined computation.
/// 
/// This trait provides a single method to compute both gradient and hessian
/// in one pass, which can be more efficient than calling them separately.
pub trait GradientLoss: Loss {
    /// Computes both gradient and hessian in a single pass for efficiency.
    /// 
    /// # Parameters
    /// - `y_true`: Ground truth target values
    /// - `y_pred`: Current model predictions
    /// 
    /// # Returns
    /// Tuple of (gradient, hessian) arrays
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Array1<f64>, Array1<f64>);
}

/// Mean Squared Error loss for regression.
/// 
/// # Formula
/// 
/// Loss: `L(y, ŷ) = ½(y - ŷ)²` (averaged across samples)
/// 
/// Gradient: `∂L/∂ŷ = (ŷ - y)`
/// 
/// Hessian: `∂²L/∂ŷ² = 2.0` (constant)
/// 
/// # When to Use
/// 
/// - Default choice for regression problems
/// - When residuals are normally distributed
/// - When outliers are not a concern
/// 
/// # Notes
/// 
/// - The *2.0 factor in gradient cancels with 1/2 in loss definition
/// - Constant hessian makes optimization well-conditioned
/// - Sensitive to outliers (error grows quadratically)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MSELoss;

impl Loss for MSELoss {
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> f64 {
        y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| (y - y_hat).powi(2))
            .sum::<f64>() / y_true.len() as f64
    }
    
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| 2.0 * (y_hat - y))
                .collect::<Vec<f64>>()
        )
    }
    
    fn hessian(&self, _y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from_elem(y_pred.len(), 2.0)
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec() // No transformation for regression
    }
    
    fn name(&self) -> &str {
        "MSE"
    }
}

impl GradientLoss for MSELoss {
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let gradient = Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| 2.0 * (y_hat - y))
                .collect::<Vec<f64>>()
        );
        let hessian = Array1::from_elem(y_pred.len(), 2.0);
        (gradient, hessian)
    }
}

/// Mean Absolute Error loss for robust regression.
/// 
/// # Formula
/// 
/// Loss: `L(y, ŷ) = |y - ŷ|` (averaged across samples)
/// 
/// Gradient: `∂L/∂ŷ = sign(ŷ - y)` (-1 if ŷ < y, +1 if ŷ > y)
/// 
/// Hessian: `∂²L/∂ŷ² ≈ 0` (almost everywhere)
/// 
/// # When to Use
/// 
/// - When robustness to outliers is important
/// - When residuals may have heavy tails
/// - When you want median-type predictions rather than mean
/// 
/// # Numerical Considerations
/// 
/// The MAE hessian is technically zero almost everywhere (except at 0 where
/// it's undefined). We approximate it with 1e-12 for numerical stability
/// in Newton-style optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MAELoss;

impl Loss for MAELoss {
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> f64 {
        y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| (y - y_hat).abs())
            .sum::<f64>() / y_true.len() as f64
    }
    
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| if y_hat > y { 1.0 } else { -1.0 })
                .collect::<Vec<f64>>()
        )
    }
    
    fn hessian(&self, _y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        // MAE has zero second derivative almost everywhere
        // Use a small constant for numerical stability
        Array1::from_elem(y_pred.len(), 1e-12)
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec()
    }
    
    fn name(&self) -> &str {
        "MAE"
    }
}

impl GradientLoss for MAELoss {
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let gradient = Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| if y_hat > y { 1.0 } else { -1.0 })
                .collect::<Vec<f64>>()
        );
        let hessian = Array1::from_elem(y_pred.len(), 1e-12);
        (gradient, hessian)
    }
}

/// Huber loss for robust regression with continuous gradient.
/// 
/// # Formula
/// 
/// For residual `r = y - ŷ`:
/// - If `|r| ≤ δ`: `L = ½r²` (quadratic region)
/// - If `|r| > δ`: `L = δ(|r| - ½δ)` (linear region)
/// 
/// Gradient: `∂L/∂ŷ = r` if `|r| ≤ δ`, else `δ·sign(r)`
/// 
/// Hessian: `∂²L/∂ŷ² = 1.0` if `|r| ≤ δ`, else `0` (approximated as 1e-12)
/// 
/// # When to Use
/// 
/// - When you want robustness but smooth optimization
/// - When residuals may be normally distributed but with outliers
/// - `δ` parameter controls robustness: smaller = more robust
/// 
/// # Parameters
/// 
/// - `delta`: Threshold where loss transitions from quadratic to linear.
///   Typical values: 1.0-2.0 (in units of target variable).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuberLoss {
    delta: f64,
}

impl HuberLoss {
    /// Creates a new Huber loss with given delta parameter.
    ///
    /// # Parameters
    /// - `delta`: Robustness threshold. Must be positive.
    ///
    /// # Panics
    /// Gradient boosting will panic during validation if `delta <= 0`.
    pub fn new(delta: f64) -> Self {
        Self { delta }
    }
}

impl Loss for HuberLoss {
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> f64 {
        y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let residual = (y - y_hat).abs();
                if residual <= self.delta {
                    0.5 * residual.powi(2)
                } else {
                    self.delta * (residual - 0.5 * self.delta)
                }
            })
            .sum::<f64>() / y_true.len() as f64
    }
    
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    let residual = y_hat - y;
                    if residual.abs() <= self.delta {
                        residual
                    } else {
                        self.delta * residual.signum()
                    }
                })
                .collect::<Vec<f64>>()
        )
    }
    
    fn hessian(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    if (y_hat - y).abs() <= self.delta {
                        1.0
                    } else {
                        1e-12 // Small constant for numerical stability
                    }
                })
                .collect::<Vec<f64>>()
        )
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.to_vec()
    }
    
    fn name(&self) -> &str {
        "Huber"
    }
}

impl GradientLoss for HuberLoss {
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let gradient = Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    let residual = y_hat - y;
                    if residual.abs() <= self.delta {
                        residual
                    } else {
                        self.delta * residual.signum()
                    }
                })
                .collect::<Vec<f64>>()
        );
        
        let hessian = Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    if (y_hat - y).abs() <= self.delta {
                        1.0
                    } else {
                        1e-12
                    }
                })
                .collect::<Vec<f64>>()
        );
        
        (gradient, hessian)
    }
}

/// Binary logistic loss for binary classification.
/// 
/// # Formula
/// 
/// For target `y ∈ {0, 1}` and raw prediction `ŷ`:
/// 
/// Loss: `L = -[y·log(σ(ŷ)) + (1-y)·log(1-σ(ŷ))]`
/// 
/// Where `σ(ŷ) = 1/(1 + e^{-ŷ})` is the sigmoid function.
/// 
/// Gradient: `∂L/∂ŷ = σ(ŷ) - y`
/// 
/// Hessian: `∂²L/∂ŷ² = σ(ŷ)·(1-σ(ŷ))`
/// 
/// # When to Use
/// 
/// - Binary classification with labels {0, 1}
/// - When calibrated probabilities are needed
/// - Default choice for binary classification
/// 
/// # Numerical Stability
/// 
/// Predictions are clipped to [1e-15, 1-1e-15] to avoid log(0) issues.
/// Raw predictions (`ŷ`) can be any real number; sigmoid converts to probabilities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLoss;

impl LogLoss {
    /// Sigmoid activation function.
    /// 
    /// Maps any real number to (0, 1) range for probability interpretation.
    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }
    
    /// Clips probabilities to avoid numerical instability in log loss.
    /// 
    /// Prevents log(0) which would produce infinite loss values.
    fn clip_probability(p: f64) -> f64 {
        p.max(1e-15).min(1.0 - 1e-15)
    }
}

impl Loss for LogLoss {
    fn loss(&self, y_true: &[f64], y_pred: &[f64]) -> f64 {
        y_true.iter()
            .zip(y_pred.iter())
            .map(|(&y, &y_hat)| {
                let p = Self::clip_probability(Self::sigmoid(y_hat));
                - (y * p.ln() + (1.0 - y) * (1.0 - p).ln())
            })
            .sum::<f64>() / y_true.len() as f64
    }
    
    fn gradient(&self, y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    let p = Self::sigmoid(y_hat);
                    p - y
                })
                .collect::<Vec<f64>>()
        )
    }
    
    fn hessian(&self, _y_true: &[f64], y_pred: &[f64]) -> Array1<f64> {
        Array1::from(
            y_pred.iter()
                .map(|&y_hat| {
                    let p = Self::sigmoid(y_hat);
                    p * (1.0 - p)
                })
                .collect::<Vec<f64>>()
        )
    }
    
    fn transform(&self, y_pred: &[f64]) -> Vec<f64> {
        y_pred.iter()
            .map(|&x| Self::sigmoid(x))
            .collect()
    }
    
    fn name(&self) -> &str {
        "LogLoss"
    }
}

impl GradientLoss for LogLoss {
    fn gradient_hessian(&self, y_true: &[f64], y_pred: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let gradient = Array1::from(
            y_true.iter()
                .zip(y_pred.iter())
                .map(|(&y, &y_hat)| {
                    let p = Self::sigmoid(y_hat);
                    p - y
                })
                .collect::<Vec<f64>>()
        );
        
        let hessian = Array1::from(
            y_pred.iter()
                .map(|&y_hat| {
                    let p = Self::sigmoid(y_hat);
                    p * (1.0 - p)
                })
                .collect::<Vec<f64>>()
        );
        
        (gradient, hessian)
    }
}

/// Factory function to create a loss implementation from configuration.
/// 
/// This function bridges the configuration enum [`LossFunction`] with
/// concrete loss implementations.
/// 
/// # Parameters
/// - `loss_function`: Configuration enum specifying which loss to create
/// 
/// # Returns
/// Boxed trait object implementing [`GradientLoss`].
pub fn create_loss(loss_function: &crate::core::config::LossFunction) -> Box<dyn GradientLoss> {
    match loss_function {
        LossFunction::MSE => Box::new(MSELoss),
        LossFunction::MAE => Box::new(MAELoss),
        LossFunction::Huber(delta) => Box::new(HuberLoss::new(*delta)),
        LossFunction::LogLoss => Box::new(LogLoss),
    }
}

