//! Decision tree implementation for gradient boosting.
//!
//! This module provides a simple, high-level decision tree interface specifically
//! designed for gradient boosting applications. Unlike traditional decision trees
//! that predict target values directly, these trees are built to fit **gradients**
//! and **hessians** from a loss function's derivatives.
//!
//! # Design
//!
//! The `DecisionTree` struct follows a **composition over inheritance** pattern,
//! delegating the actual tree construction to a [`TreeBuilder`]. This separation
//! keeps the public API clean while encapsulating complex splitting logic.
//!
//! # Key Features
//!
//! - Built for gradient boosting (operates on gradients/hessians, not raw targets)
//! - Configurable depth, leaf size, and regularization
//! - Thread-safe tree fitting
//! - Integration with the [`FeatureMatrix`] data structure
//!
//! # Related Types
//!
//! - [`TreeBuilder`]: Handles the actual tree construction algorithm
//! - [`super::Tree`]: The fitted tree structure returned by [`fit`](DecisionTree::fit)
//! - [`FeatureMatrix`]: The feature storage format used for training

use super::{TreeNode, TreeBuilder};
use crate::data::FeatureMatrix;

/// A decision tree for gradient boosting.
///
/// This struct represents a trainable decision tree that fits gradients and hessians
/// rather than raw target values. It's a lightweight wrapper around [`TreeBuilder`]
/// that provides a clean public interface for tree fitting in boosting ensembles.
///
/// # Usage
///
/// The tree is typically created once with hyperparameters, then called repeatedly
/// during boosting iterations to fit new trees to the current gradients.
///
/// # Hyperparameters
///
/// - `max_depth`: Maximum tree depth (controls model complexity)
/// - `min_samples_split`: Minimum samples required to split an internal node
/// - `min_samples_leaf`: Minimum samples required in each leaf node
/// - `min_impurity_decrease`: Minimum impurity reduction required to make a split
/// - `max_features`: Number of features to consider for splits (`None` = all features)
/// - `lambda`: L2 regularization on leaf weights
pub struct DecisionTree {
    /// Internal builder that handles the actual tree construction.
    builder: TreeBuilder,
}

impl DecisionTree {
    /// Creates a new decision tree with the specified hyperparameters.
    ///
    /// # Arguments
    ///
    /// * `max_depth` - Maximum depth of the tree (typically 3-10 for boosting)
    /// * `min_samples_split` - Minimum number of samples to consider splitting a node
    /// * `min_samples_leaf` - Minimum number of samples required in a leaf node
    /// * `min_impurity_decrease` - Minimum impurity decrease required to split (pre-pruning)
    /// * `max_features` - Number of features to consider per split (`None` = use all)
    /// * `lambda` - L2 regularization parameter for leaf values
    ///
    /// # Returns
    ///
    /// A new `DecisionTree` instance ready for fitting
    pub fn new(
        max_depth: usize,
        min_samples_split: usize,
        min_samples_leaf: usize,
        min_impurity_decrease: f64,
        max_features: Option<usize>,
        lambda: f64,
    ) -> Self {
        Self {
            builder: TreeBuilder::new(
                max_depth,
                min_samples_split,
                min_samples_leaf,
                min_impurity_decrease,
                max_features,
                lambda,
            ),
        }
    }

    /// Fits the tree to the given gradients and hessians.
    ///
    /// This method builds a decision tree by recursively finding splits that minimize
    /// the loss function approximated by the gradients and hessians. The resulting
    /// tree can be used to make predictions that will be added to the ensemble.
    ///
    /// # Arguments
    ///
    /// * `features` - Reference to the training feature matrix
    /// * `gradients` - First derivatives of the loss w.r.t. predictions (from objective)
    /// * `hessians` - Second derivatives of the loss w.r.t. predictions (from objective)
    ///
    /// # Returns
    ///
    /// A [`Result`] containing the fitted [`super::Tree`] on success, or a
    /// [`CoreError`](crate::core::CoreError) if tree construction fails.
    ///
    /// # Errors
    ///
    /// This method can fail due to:
    /// - Invalid input data (empty arrays, mismatched lengths)
    /// - Numerical instability in split computation
    /// - Invalid hyperparameter configuration
    pub fn fit(
        &self,
        features: &FeatureMatrix,
        gradients: &[f64],
        hessians: &[f64],
    ) -> Result<super::Tree, crate::core::CoreError> {
         Ok(self.builder.build_tree(features, gradients, hessians)?)
    }
}
