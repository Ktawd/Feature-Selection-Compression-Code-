# Unified Numerical and Categorical Feature Selection with Feature Compression

## Project Overview

This project develops a unified feature selection framework that combines numerical, categorical, and ordinal feature processing into a single machine learning pipeline. The goal is to identify the most informative features in a dataset while reducing unnecessary complexity and maintaining predictive performance.

The framework integrates multiple feature selection algorithms with a feature compression technique to improve how datasets containing mixed feature types are represented, processed, and evaluated.

Rather than treating numerical and categorical variables as separate feature selection problems, this implementation brings them together into one unified feature matrix. It also preserves the relationship between encoded columns and their original features, ensuring that feature selection operates on complete original features rather than individual encoded columns.

## Key Features

### 1. Unified Feature Processing
- Automatically identifies numerical, categorical, and ordinal features.
- Handles missing numerical values through median imputation.
- Handles missing categorical values by assigning them a separate category.
- Supports one-hot encoding and raw integer encoding.
- Standardizes numerical and ordinal features when using one-hot encoding.
- Groups encoded columns under their original features so that feature selection operates on complete features.

### 2. Feature Compression
Implements a target-based categorical feature compression method to reduce the number of distinct categories while preserving useful information about the prediction target.

The compression process includes:
- Entropy-based information measurement.
- Mutual information scoring.
- Lazy greedy boundary selection.
- Grouping categorical values into a smaller number of categories.
- Learning compression mappings from training data and applying them to validation and test data.

The current configuration activates compression on the `cp` feature, reducing it into three groups.

### 3. Feature Selection Algorithms

The framework compares three feature selection approaches:

**Greedy Feature Selection**
- Iteratively selects the feature that provides the greatest improvement to the objective function.
- Builds a ranked list of important features.

**Randomized Feature Selection**
- Evaluates a randomized subset of candidate features at each selection step.
- Reduces the number of candidate evaluations required during feature selection.

**Priority Queue Feature Selection**
- Uses a priority queue to organize candidate features based on their estimated gains.
- Re-evaluates feature gains as selections are made.

### 4. Model Evaluation

The framework uses Logistic Regression as its classification model and supports two feature selection objectives:

- Cross-validated Log Loss.
- Projection-based feature selection.

Model performance is evaluated using:
- ROC-AUC
- Accuracy
- Log Loss

Repeated stratified cross-validation is used with five folds and three repeats to compare the performance of the different feature selection algorithms.

Preprocessing and feature selection are fitted within each outer training fold, while the held-out test fold is reserved for performance evaluation.

## Datasets

The project currently supports two datasets:

**Heart Disease UCI**
- Default dataset.
- Retrieved through KaggleHub.
- Uses the `num` column to create a binary heart disease classification target.

**Breast Cancer Recurrence**
- Retrieved through the UCI Machine Learning Repository.
- Uses recurrence status as a binary classification target.

Additional datasets can be incorporated by extending the existing data-loading function.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- KaggleHub
- UCI Machine Learning Repository (`ucimlrepo`)

## Outputs

The notebook generates several outputs to help analyze and compare the feature selection methods:

- Unified feature matrices.
- Selected feature rankings.
- Feature selection results.
- ROC-AUC comparison plots.
- Accuracy comparison plots.
- Log Loss comparison plots.
- Feature selection stability analysis across cross-validation folds.

## Project Objective

The primary objective is to develop and evaluate a unified feature selection approach that can handle mixed-type datasets while incorporating categorical feature compression.

By combining numerical and categorical preprocessing, supervised feature compression, and multiple feature selection algorithms, this project explores ways to reduce feature complexity, identify informative variables, and evaluate their impact on classification performance.

The framework is designed to be extensible, allowing additional datasets, feature types, compression configurations, and feature selection methods to be incorporated in future development.
