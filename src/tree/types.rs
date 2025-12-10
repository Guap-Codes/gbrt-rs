//! Core data structures for decision trees in gradient boosting.
//!
//! This module defines the fundamental types used to represent decision trees:
//! - [`TreeNode`]: The recursive enum representing internal splits and leaf nodes
//! - [`Tree`]: The complete tree structure with metadata and prediction methods
//!
//! # Design
//!
//! These types are specifically designed for gradient boosting trees that are built
//! to fit **gradients and hessians** rather than raw target values. Each node stores
//! the necessary statistics (samples, gains, gradients, hessians) for both training
//! diagnostics and feature importance calculation.
//!
//! # Serialization
//!
//! Both [`Tree`] and [`TreeNode`] implement [`serde::Serialize`] and [`serde::Deserialize`],
//! enabling model persistence and cross-language model exchange.
//!
//! # Thread Safety
//!
//! Trees are immutable after construction and contain no interior mutability, making them
//! both [`Send`] and [`Sync`] for safe concurrent prediction.

use serde::{Deserialize, Serialize};

/// Recursive enum representing a node in a decision tree.
///
/// `TreeNode` can be either:
/// - [`Internal`]: A decision node that splits on a feature threshold
/// - [`Leaf`]: A terminal node that stores the prediction value
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TreeNode {
    /// Internal node that splits data based on a feature threshold.
    ///
    /// The split is defined by `feature_index` and `split_value`. Samples where
    /// `feature[feature_index] <= split_value` go to the left child, others go right.
    Internal {
        /// Index of the feature to split on.
        feature_index: usize,
        /// Threshold value for the split.
        split_value: f64,
            /// Left subtree (samples <= split_value).
        left: Box<Tree>,
        /// Right subtree (samples > split_value).
        right: Box<Tree>,
        /// Improvement in loss from this split (used for pruning and importance).
        gain: f64,
        /// Number of samples that reached this node.
        samples: usize,
    },
    /// Terminal node that stores the prediction value.
    Leaf {
        /// Prediction value for samples reaching this leaf.
        value: f64,
        /// Number of samples in this leaf.
        samples: usize,
        /// Sum of gradients for samples in this leaf (used for diagnostics).
        sum_gradients: f64,
        /// Sum of hessians for samples in this leaf (used for diagnostics).
        sum_hessians: f64,
    },
}

impl TreeNode {
    /// Checks if this node is a leaf.
    ///
    /// # Returns
    ///
    /// `true` for leaf nodes, `false` for internal nodes.
    pub fn is_leaf(&self) -> bool {
        matches!(self, TreeNode::Leaf { .. })
    }
    
    /// Returns the prediction value from a leaf node.
    ///
    /// # Panics
    ///
    /// Panics if called on an internal node. Always check [`is_leaf`](Self::is_leaf) first.
    pub fn value(&self) -> f64 {
        match self {
            TreeNode::Leaf { value, .. } => *value,
            _ => panic!("Cannot get value from internal node"),
        }
    }
   
    /// Returns the number of samples in this node.
    pub fn samples(&self) -> usize {
        match self {
            TreeNode::Internal { samples, .. } => *samples,
            TreeNode::Leaf { samples, .. } => *samples,
        }
    }
}

/// Complete decision tree structure with metadata and prediction capabilities.
///
/// A `Tree` encapsulates the root node and computed statistics like depth and leaf count.
/// It provides methods for single-sample prediction and feature importance calculation.
///
/// # Construction
///
/// Trees are typically constructed by [`TreeBuilder`](super::TreeBuilder) during boosting
/// iterations, not directly by user code.
///
/// # Prediction
///
/// The [`predict`](Self::predict) method performs a recursive traversal from root to leaf.
///
/// # Feature Importance
///
/// Importance is calculated as the sum of gains for each feature across all splits,
/// providing insight into which features drive the model's decisions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tree {
    /// Root node of the tree (entry point for predictions).
    root: TreeNode,
    /// Maximum depth from root to deepest leaf.
    depth: usize,
    /// Total number of leaf nodes in the tree.
    n_leaves: usize,
}

impl Tree {
    /// Creates a new tree from its root node and statistics.
    ///
    /// # Arguments
    ///
    /// * `root` - Root node of the constructed tree
    /// * `depth` - Maximum depth (0 = single leaf)
    /// * `n_leaves` - Number of leaf nodes
    ///
    /// # Returns
    ///
    /// A new `Tree` instance
    pub fn new(root: TreeNode, depth: usize, n_leaves: usize) -> Self {
        Self { root, depth, n_leaves }
    }
    
    /// Returns a reference to the root node.
    ///
    /// This is the primary accessor for tree introspection.
    pub fn root(&self) -> &TreeNode {
        &self.root
    }
   
    /// Returns the number of leaf nodes in the tree.
    pub fn n_leaves(&self) -> usize {
        self.n_leaves
    }

    /// Returns the maximum depth of the tree.
    ///
    /// Depth is measured as the number of edges from root to deepest leaf.
    /// A single leaf node has depth 1.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Alternative accessor for the root node (identical to [`root`](Self::root)).
    ///
    /// Provided for API compatibility with some tree implementations.
    pub fn root_node(&self) -> &TreeNode {
        &self.root
    }

    /// Predicts the target value for a single feature vector.
    ///
    /// Traverses the tree from root to leaf following splits based on feature values.
    ///
    /// # Arguments
    ///
    /// * `features` - Slice of feature values, length must equal number of features in training data
    ///
    /// # Returns
    ///
    /// Prediction value for this sample
    ///
    /// # Panics
    ///
    /// May panic if `features` slice is shorter than the highest `feature_index` in the tree.
    pub fn predict(&self, features: &[f64]) -> f64 {
        self.predict_node(&self.root, features)
    }
   
    /// Recursive helper for traversing the tree.
    ///
    /// # Arguments
    ///
    /// * `node` - Current node being evaluated
    /// * `features` - Feature vector for prediction
    ///
    /// # Returns
    ///
    /// Value from the leaf node reached by traversal
    fn predict_node(&self, node: &TreeNode, features: &[f64]) -> f64 {
        match node {
            TreeNode::Internal { 
                feature_index, 
                split_value, 
                left, 
                right, 
                .. 
            } => {
                if features[*feature_index] <= *split_value {
                    // Access the root TreeNode of the left Tree
                    self.predict_node(&left.root, features)
                } else {
                    // Access the root TreeNode of the right Tree
                    self.predict_node(&right.root, features)
                }
            }
            TreeNode::Leaf { value, .. } => *value,
        }
    }
    
    /// Computes feature importance scores based on split gains.
    ///
    /// Importance for a feature is calculated as the sum of gains from all splits
    /// that use that feature. Features that produce larger improvements to the loss
    /// are considered more important.
    ///
    /// # Returns
    ///
    /// Vector of `(feature_index, importance_score)` pairs sorted in descending order
    /// by importance.
    ///
    /// # Algorithm
    ///
    /// Recursively traverses the tree and accumulates the `gain` from each internal
    /// node into a running total per `feature_index`.
    pub fn feature_importance(&self) -> Vec<(usize, f64)> {
        let mut importance = std::collections::HashMap::new();
        self.collect_feature_importance(&self.root, &mut importance);
        
        let mut result: Vec<(usize, f64)> = importance.into_iter().collect();
        result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        result
    }

    /// Recursively accumulates feature importance from internal nodes.
    ///
    /// # Arguments
    ///
    /// * `node` - Current node being processed
    /// * `importance` - Mutable hashmap accumulating importance scores
    ///
    /// # Returns
    ///
    /// Total gain from this subtree (used for validation)
    fn collect_feature_importance(
        &self, 
        node: &TreeNode, 
        importance: &mut std::collections::HashMap<usize, f64>
    ) -> f64 {
        match node {
            TreeNode::Internal { 
                feature_index, 
                gain, 
                left, 
                right, 
                .. 
            } => {
                *importance.entry(*feature_index).or_insert(0.0) += *gain;
                // Access the root TreeNode of the left and right Trees
                let left_gain = self.collect_feature_importance(&left.root, importance);
                let right_gain = self.collect_feature_importance(&right.root, importance);
                *gain + left_gain + right_gain
            }
            TreeNode::Leaf { .. } => 0.0,
        }
    }
}

