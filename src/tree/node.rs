//! Tree construction logic for gradient boosting.
//!
//! This module provides [`TreeBuilder`], a flexible component for building decision trees
//! optimized for gradient boosting. Unlike traditional decision trees that fit directly to
//! target values, trees built by this module operate on **gradients** and **hessians** from
//! the loss function, enabling second-order optimization.
//!
//! # Architecture
//!
//! The builder uses a **strategy pattern** with pluggable components:
//! - [`Splitter`]: Finds optimal split points (default: [`BestSplitter`])
//! - [`SplitCriterion`]: Evaluates split quality (default: [`MSECriterion`])
//! - [`FeatureMatrix`] via [`thiserror::Error`]
//!
//! This design allows easy experimentation with different splitting algorithms
//! and criteria while keeping the core tree-building logic generic.
//!
//! # Tree Building Process
//!
//! 1. **Stopping Condition Check**: Verify depth, sample count, and gradient magnitude
//! 2. **Feature Sampling**: Select subset of features if `max_features` is set
//! 3. **Split Search**: Delegate to splitter to find best feature/threshold
//! 4. **Gain Evaluation**: Check if split provides sufficient improvement
//! 5. **Recursion**: Build left/right subtrees on split subsets
//! 6. **Leaf Creation**: Compute optimal leaf values using the criterion
//!
//! # Regularization
//!
//! The builder incorporates multiple regularization techniques:
//! - `lambda`: L2 regularization on leaf values (weight decay)
//! - `min_samples_split/leaf`: Control tree complexity via sample thresholds
//! - `min_impurity_decrease`: Pre-pruning based on gain threshold
//! - `max_features`: Feature subsampling (like random forests)
//!
//! [`Splitter`]: super::splitter::Splitter
//! [`BestSplitter`]: super::splitter::BestSplitter
//! [`MSECriterion`]: super::criterion::MSECriterion

use serde::{Deserialize, Serialize};
use super::{Tree, TreeNode, TreeError, TreeResult};
use crate::data::FeatureMatrix;

/// Flexible tree builder with pluggable components and comprehensive regularization.
///
/// `TreeBuilder` encapsulates the recursive tree construction algorithm used in
/// gradient boosting. It supports custom splitters, criteria, and various
/// regularization parameters to control tree complexity and prevent overfitting.
///
/// # Defaults
///
/// - Splitter: [`BestSplitter`] (exhaustive search over feature thresholds)
/// - Criterion: [`MSECriterion`] with the provided `lambda`
///
/// # Thread Safety
///
/// The builder can be reused across multiple boosting iterations. All state
/// is maintained in local variables during [`build_tree`](TreeBuilder::build_tree).
pub struct TreeBuilder {
    /// Maximum depth of the tree (controls model complexity).
    pub max_depth: usize,
    /// Minimum samples required to split an internal node.
    pub min_samples_split: usize,
    /// Minimum samples required in each leaf node.
    pub min_samples_leaf: usize,
    /// Minimum impurity reduction required to make a split (pre-pruning).
    pub min_impurity_decrease: f64,
    /// Number of features to consider per split (`None` = use all).
    pub max_features: Option<usize>,
    /// L2 regularization parameter for leaf values.
    pub lambda: f64,

    /// Strategy for finding optimal splits (pluggable).
    splitter: Box<dyn super::splitter::Splitter>,
    /// Metric for evaluating split quality (pluggable).
    criterion: Box<dyn super::criterion::SplitCriterion>,}

impl TreeBuilder {
    /// Creates a new tree builder with default splitter and criterion.
    ///
    /// # Arguments
    ///
    /// * `max_depth` - Maximum tree depth (typically 3-10 for boosting)
    /// * `min_samples_split` - Minimum samples to consider splitting a node
    /// * `min_samples_leaf` - Minimum samples required in leaf nodes
    /// * `min_impurity_decrease` - Minimum gain required to split (pre-pruning)
    /// * `max_features` - Number of features to sample per split (`None` = all)
    /// * `lambda` - L2 regularization parameter for leaf weights
    ///
    /// # Returns
    ///
    /// A `TreeBuilder` instance with [`BestSplitter`] and [`MSECriterion`]
    pub fn new(
        max_depth: usize,
        min_samples_split: usize,
        min_samples_leaf: usize,
        min_impurity_decrease: f64,
        max_features: Option<usize>,
        lambda: f64,
    ) -> Self {
        let splitter = Box::new(super::splitter::BestSplitter::default());
        let criterion = Box::new(super::criterion::MSECriterion::new(lambda));
        
        Self {
            max_depth,
            min_samples_split,
            min_samples_leaf,
            min_impurity_decrease,
            max_features,
            lambda,
            splitter,
            criterion,
        }
    }
    
    /// Replaces the default splitter with a custom implementation.
    ///
    /// This enables experimenting with different split-finding algorithms
    /// (e.g., approximate, histogram-based, or random splits).
    ///
    /// # Arguments
    ///
    /// * `splitter` - Boxed trait object implementing [`Splitter`]
    ///
    /// # Returns
    ///
    /// Self with updated splitter (builder pattern)
    pub fn with_splitter(mut self, splitter: Box<dyn super::splitter::Splitter>) -> Self {
        self.splitter = splitter;
        self
    }
    
    /// Replaces the default criterion with a custom implementation.
    ///
    /// This allows using different split evaluation metrics (e.g., custom losses
    /// or regularization schemes).
    ///
    /// # Arguments
    ///
    /// * `criterion` - Boxed trait object implementing [`SplitCriterion`]
    ///
    /// # Returns
    ///
    /// Self with updated criterion (builder pattern)
    pub fn with_criterion(mut self, criterion: Box<dyn super::criterion::SplitCriterion>) -> Self {
        self.criterion = criterion;
        self
    }
    
    /// Builds a complete decision tree from gradients and hessians.
    ///
    /// This is the main entry point that:
    /// 1. Validates input dimensions
    /// 2. Recursively builds the tree via [`build_tree_node`](Self::build_tree_node)
    /// 3. Computes final tree statistics (depth, leaf count)
    ///
    /// # Arguments
    ///
    /// * `features` - Training feature matrix
    /// * `gradients` - First derivatives of loss w.r.t predictions (from objective)
    /// * `hessians` - Second derivatives of loss w.r.t predictions (from objective)
    ///
    /// # Returns
    ///
    /// A [`TreeResult`] containing the fitted [`Tree`] structure
    ///
    /// # Errors
    ///
    /// Returns [`TreeError::BuildingError`] if dimensions mismatch
    /// Returns [`TreeError::CriterionError`] if leaf computation fails
    /// Returns [`TreeError::SplitterError`] if split search fails
    pub fn build_tree(
        &self,
        features: &FeatureMatrix,
        gradients: &[f64],
        hessians: &[f64],
    ) -> TreeResult<Tree> {
        if features.n_samples() != gradients.len() || gradients.len() != hessians.len() {
            return Err(TreeError::BuildingError(
                format!("Mismatched dimensions: features has {} samples, gradients has {}, hessians has {}",
                    features.n_samples(), gradients.len(), hessians.len())
            ));
        }
        
        let root = self.build_tree_node(features, gradients, hessians, 0)?;
        let (depth, n_leaves) = self.compute_tree_stats(&root);
        Ok(Tree::new(root, depth, n_leaves))
    }
    
    /// Recursively builds a tree node (internal or leaf).
    ///
    /// This private method implements the core recursive algorithm:
    /// - Base case: Create leaf if stopping conditions met
    /// - Recursive case: Find best split, build left/right subtrees
    ///
    /// # Arguments
    ///
    /// * `features` - Feature matrix for current node
    /// * `gradients` - Gradients for samples in this node
    /// * `hessians` - Hessians for samples in this node
    /// * `depth` - Current depth in the tree
    ///
    /// # Returns
    ///
    /// A [`TreeNode`] (either leaf or internal)
    ///
    /// # Stopping Conditions
    ///
    /// - Maximum depth reached
    /// - Too few samples (`min_samples_split`)
    /// - Gradients are near-zero (converged)
    /// - No valid split found
    /// - Insufficient gain improvement
    fn build_tree_node(
        &self,
        features: &FeatureMatrix,
        gradients: &[f64],
        hessians: &[f64],
        depth: usize,
    ) -> TreeResult<TreeNode> {
        let n_samples = gradients.len();
        
        // Check stopping conditions
        if depth >= self.max_depth 
            || n_samples < self.min_samples_split
            || self.should_stop(gradients, hessians) {
            
            let value = self.criterion.compute_leaf_value(gradients, hessians)
                .map_err(TreeError::CriterionError)?;
            return Ok(TreeNode::Leaf {
                value,
                samples: n_samples,
                sum_gradients: gradients.iter().sum(),
                sum_hessians: hessians.iter().sum(),
            });
        }
        
        // Find best split using the splitter
        let feature_indices = self.select_features_to_try(features.n_features());
        if let Some(split_candidate) = self.splitter.find_best_split(
            features, gradients, hessians, &feature_indices, self.min_samples_leaf, self.lambda
        ).map_err(TreeError::SplitterError)? {
            
            let gain = self.criterion.compute_gain(
                features, gradients, hessians, 
                &split_candidate.left_indices, &split_candidate.right_indices
            ).map_err(TreeError::CriterionError)?;
            
            if gain < self.min_impurity_decrease {
                // Split doesn't provide sufficient improvement
                let value = self.criterion.compute_leaf_value(gradients, hessians)
                    .map_err(TreeError::CriterionError)?;
                return Ok(TreeNode::Leaf {
                    value,
                    samples: n_samples,
                    sum_gradients: gradients.iter().sum(),
                    sum_hessians: hessians.iter().sum(),
                });
            }
            
            // Build left subtree
            let left_features = features.select_samples(&split_candidate.left_indices)?;
            let left_gradients: Vec<f64> = split_candidate.left_indices.iter()
                .map(|&i| gradients[i]).collect();
            let left_hessians: Vec<f64> = split_candidate.left_indices.iter()
                .map(|&i| hessians[i]).collect();
            
            let left_node = self.build_tree_node(&left_features, &left_gradients, &left_hessians, depth + 1)?;
            
            // Build right subtree
            let right_features = features.select_samples(&split_candidate.right_indices)?;
            let right_gradients: Vec<f64> = split_candidate.right_indices.iter()
                .map(|&i| gradients[i]).collect();
            let right_hessians: Vec<f64> = split_candidate.right_indices.iter()
                .map(|&i| hessians[i]).collect();
            
            let right_node = self.build_tree_node(&right_features, &right_gradients, &right_hessians, depth + 1)?;
            
            Ok(TreeNode::Internal {
                feature_index: split_candidate.feature_index,
                split_value: split_candidate.split_value,
                left: Box::new(Tree::new(left_node, 0, 0)), // stats computed later
                right: Box::new(Tree::new(right_node, 0, 0)),
                gain,
                samples: n_samples,
            })
        } else {
            // No valid split found
            let value = self.criterion.compute_leaf_value(gradients, hessians)
                .map_err(TreeError::CriterionError)?;
            Ok(TreeNode::Leaf {
                value,
                samples: n_samples,
                sum_gradients: gradients.iter().sum(),
                sum_hessians: hessians.iter().sum(),
            })
        }
    }
    
    /// Checks if tree construction should stop due to convergence.
    ///
    /// Stops when all gradients are near-zero, indicating the loss cannot be
    /// significantly reduced further at this node.
    ///
    /// # Arguments
    ///
    /// * `gradients` - Gradients in the current node
    /// * `hessians` - Hessians in the current node (unused but kept for consistency)
    ///
    /// # Returns
    ///
    /// `true` if construction should stop
    fn should_stop(&self, gradients: &[f64], hessians: &[f64]) -> bool {
        // Stop if all gradients are very small (no improvement possible)
        let max_gradient = gradients.iter()
            .map(|g| g.abs())
            .fold(0.0_f64, |a: f64, b: f64| a.max(b));
        max_gradient < 1e-8
    }
    
    /// Samples a subset of features to consider for splitting.
    ///
    /// Implements feature subsampling similar to random forests, which can
    /// improve generalization and speed up training.
    ///
    /// # Arguments
    ///
    /// * `n_features` - Total number of features in the dataset
    ///
    /// # Returns
    ///
    /// Vector of feature indices to try for this split
    fn select_features_to_try(&self, n_features: usize) -> Vec<usize> {
        match self.max_features {
            Some(max_features) if max_features < n_features => {
                use rand::seq::SliceRandom;
                use rand::thread_rng;
                
                let mut rng = thread_rng();
                let mut features: Vec<usize> = (0..n_features).collect();
                features.shuffle(&mut rng);
                features.into_iter().take(max_features).collect()
            }
            _ => (0..n_features).collect(),
        }
    }

    /// Computes final tree statistics (depth and leaf count).
    ///
    /// Traverses the completed tree to calculate:
    /// - Maximum depth from root to deepest leaf
    /// - Total number of leaf nodes
    ///
    /// # Arguments
    ///
    /// * `node` - Root node of the completed tree
    ///
    /// # Returns
    ///
    /// Tuple of `(max_depth, n_leaves)`
    fn compute_tree_stats(&self, node: &TreeNode) -> (usize, usize) {
        match node {
            TreeNode::Internal { left, right, .. } => {
                let (left_depth, left_leaves) = self.compute_tree_stats(left.root());
                let (right_depth, right_leaves) = self.compute_tree_stats(right.root());
                (left_depth.max(right_depth) + 1, left_leaves + right_leaves)
            }
            TreeNode::Leaf { .. } => (1, 1),
        }
    }
}

