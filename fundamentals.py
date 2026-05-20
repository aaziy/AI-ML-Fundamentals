"""
AI Assignment 02: Fundamentals
Machine Learning basics and foundational concepts

Topics:
- Data preprocessing and preparation
- Feature scaling and normalization
- Train/test split and cross-validation
- Basic evaluation metrics
- Simple baseline models
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_iris, load_digits
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# ============================================================================
# 1. DATA PREPROCESSING PATTERNS
# ============================================================================

class DataPreprocessor:
    """✓ Complete data preprocessing pipeline"""
    
    @staticmethod
    def handle_missing_values(X, strategy='mean'):
        """
        Handle missing values in dataset
        
        Strategies:
        - 'mean': Replace with column mean
        - 'median': Replace with column median
        - 'drop': Remove rows with missing values
        """
        X = X.copy()
        
        if strategy == 'mean':
            means = np.nanmean(X, axis=0)
            for i in range(X.shape[1]):
                mask = np.isnan(X[:, i])
                X[mask, i] = means[i]
        
        elif strategy == 'median':
            medians = np.nanmedian(X, axis=0)
            for i in range(X.shape[1]):
                mask = np.isnan(X[:, i])
                X[mask, i] = medians[i]
        
        elif strategy == 'drop':
            X = X[~np.isnan(X).any(axis=1)]
        
        return X
    
    @staticmethod
    def remove_outliers(X, threshold=3):
        """Remove outliers using z-score method"""
        from scipy import stats
        z_scores = np.abs(stats.zscore(X, axis=0))
        return X[(z_scores < threshold).all(axis=1)]
    
    @staticmethod
    def normalize_features(X_train, X_test=None):
        """
        Normalize features to [0, 1] range
        
        ✓ CORRECT: Scale training data, apply to test data
        ❌ WRONG: Scale both together (data leakage)
        """
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    @staticmethod
    def standardize_features(X_train, X_test=None):
        """
        Standardize features (zero mean, unit variance)
        
        Better than normalization for many algorithms
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled

# ============================================================================
# 2. TRAIN/TEST SPLIT AND VALIDATION
# ============================================================================

def demonstrate_train_test_split():
    """✓ Correct train/test split pattern"""
    print("\n" + "="*70)
    print("TRAIN/TEST SPLIT AND CROSS-VALIDATION")
    print("="*70)
    
    # Load data
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # ✓ CORRECT: Split first, then preprocess
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # ✓ CORRECT: Fit scaler only on training data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)  # Use training data statistics
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Feature dimensions: {X_train.shape[1]}")
    
    # Train model
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    if train_acc - test_acc > 0.1:
        print("⚠️  Warning: Large gap indicates overfitting")
    elif test_acc < 0.7:
        print("⚠️  Warning: Low test accuracy indicates underfitting")
    else:
        print("✓ Good generalization")
    
    return model, X_test, y_test

def demonstrate_cross_validation():
    """✓ K-Fold cross-validation"""
    print("\n" + "="*70)
    print("K-FOLD CROSS-VALIDATION")
    print("="*70)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    model = LogisticRegression(max_iter=200, random_state=42)
    
    # 5-fold cross-validation
    scores = cross_val_score(model, X, y, cv=5)
    
    print(f"Fold scores: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f}")
    print(f"Std deviation: {scores.std():.4f}")
    print(f"Confidence interval: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
    
    # Manual k-fold to understand the process
    print("\nManual 3-fold cross-validation:")
    kfold = KFold(n_splits=3, shuffle=True, random_state=42)
    
    fold = 1
    for train_idx, test_idx in kfold.split(X):
        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        model.fit(X_train_fold, y_train_fold)
        score = model.score(X_test_fold, y_test_fold)
        print(f"Fold {fold}: {score:.4f}")
        fold += 1

# ============================================================================
# 3. EVALUATION METRICS
# ============================================================================

def demonstrate_regression_metrics():
    """✓ Regression evaluation metrics"""
    print("\n" + "="*70)
    print("REGRESSION METRICS")
    print("="*70)
    
    # Simple regression example
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 5, 4, 5])
    
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    
    # MSE (Mean Squared Error)
    mse = mean_squared_error(y, y_pred)
    print(f"MSE: {mse:.4f}")
    print("  → Lower is better")
    print("  → Penalizes large errors more")
    
    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mse)
    print(f"RMSE: {rmse:.4f}")
    print("  → Same units as target variable")
    
    # MAE (Mean Absolute Error)
    mae = np.mean(np.abs(y - y_pred))
    print(f"MAE: {mae:.4f}")
    print("  → Less sensitive to outliers")
    
    # R² Score
    from sklearn.metrics import r2_score
    r2 = r2_score(y, y_pred)
    print(f"R² Score: {r2:.4f}")
    print("  → Percentage of variance explained")
    print("  → 0 to 1 range (1 is perfect)")

def demonstrate_classification_metrics(model, X_test, y_test):
    """✓ Classification evaluation metrics"""
    print("\n" + "="*70)
    print("CLASSIFICATION METRICS")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("  → Correct predictions / Total predictions")
    print("  → Good for balanced datasets")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    print("  → Rows: True labels")
    print("  → Columns: Predicted labels")
    
    # Per-class precision and recall
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    print(f"\nPrecision: {precision:.4f}")
    print("  → True Positives / (True Positives + False Positives)")
    print("  → 'Of predicted positives, how many are correct?'")
    
    print(f"Recall: {recall:.4f}")
    print("  → True Positives / (True Positives + False Negatives)")
    print("  → 'Of actual positives, how many did we find?'")
    
    print(f"F1 Score: {f1:.4f}")
    print("  → Harmonic mean of precision and recall")
    print("  → Balanced metric")

# ============================================================================
# 4. FEATURE SCALING COMPARISON
# ============================================================================

def demonstrate_feature_scaling():
    """✓ Why and when to scale features"""
    print("\n" + "="*70)
    print("FEATURE SCALING IMPORTANCE")
    print("="*70)
    
    # Create data with different scales
    # Feature 1: [0, 10] (house bedrooms)
    # Feature 2: [0, 500000] (house price)
    
    X = np.array([
        [1, 100000],
        [2, 200000],
        [3, 300000],
        [4, 400000],
        [5, 500000]
    ])
    
    print("Original features (very different scales):")
    print(f"Feature 1 range: {X[:, 0].min()} - {X[:, 0].max()}")
    print(f"Feature 2 range: {X[:, 1].min()} - {X[:, 1].max()}")
    
    # Impact on different algorithms
    print("\nImpact on algorithms:")
    print("  → Distance-based (KNN, SVM, K-means):")
    print("    Feature 2 dominates due to larger scale")
    print("  → Gradient-based (Linear Regression, Neural Networks):")
    print("    Learning rates need adjustment for different scales")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\nAfter standardization:")
    print(f"Feature 1 mean: {X_scaled[:, 0].mean():.4f}, std: {X_scaled[:, 0].std():.4f}")
    print(f"Feature 2 mean: {X_scaled[:, 1].mean():.4f}, std: {X_scaled[:, 1].std():.4f}")
    print("✓ Both features now on equal footing")

# ============================================================================
# 5. BASELINE MODELS
# ============================================================================

class SimpleBaseline:
    """✓ Start with simple baselines"""
    
    @staticmethod
    def regression_baseline():
        """Predict the mean (simplest baseline)"""
        print("\n" + "="*70)
        print("REGRESSION BASELINE")
        print("="*70)
        
        # Real model
        from sklearn.ensemble import RandomForestRegressor
        
        X = np.random.rand(100, 5) * 10
        y = X[:, 0] * 2 + X[:, 1] + np.random.randn(100)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Baseline: Predict mean
        baseline_pred = np.full_like(y_test, y_train.mean())
        baseline_mse = mean_squared_error(y_test, baseline_pred)
        
        # Real model
        model = RandomForestRegressor(random_state=42)
        model.fit(X_train, y_train)
        model_mse = mean_squared_error(y_test, model.predict(X_test))
        
        print(f"Baseline (predict mean) MSE: {baseline_mse:.4f}")
        print(f"Random Forest MSE: {model_mse:.4f}")
        print(f"Improvement: {((baseline_mse - model_mse) / baseline_mse * 100):.1f}%")
    
    @staticmethod
    def classification_baseline():
        """Predict the most common class (simplest baseline)"""
        print("\n" + "="*70)
        print("CLASSIFICATION BASELINE")
        print("="*70)
        
        from sklearn.ensemble import RandomForestClassifier
        
        iris = load_iris()
        X, y = iris.data, iris.target
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Baseline: Predict most common class
        most_common = np.bincount(y_train).argmax()
        baseline_pred = np.full_like(y_test, most_common)
        baseline_acc = accuracy_score(y_test, baseline_pred)
        
        # Real model
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)
        model_acc = model.score(X_test, y_test)
        
        print(f"Baseline accuracy: {baseline_acc:.4f}")
        print(f"Random Forest accuracy: {model_acc:.4f}")
        print(f"Improvement: {((model_acc - baseline_acc) / baseline_acc * 100):.1f}%")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("AI FUNDAMENTALS: Data Preprocessing & Evaluation")
    print("="*70)
    
    # 1. Demonstrate train/test split
    model, X_test, y_test = demonstrate_train_test_split()
    
    # 2. Demonstrate cross-validation
    demonstrate_cross_validation()
    
    # 3. Demonstrate metrics
    demonstrate_classification_metrics(model, X_test, y_test)
    demonstrate_regression_metrics()
    
    # 4. Feature scaling
    demonstrate_feature_scaling()
    
    # 5. Baselines
    SimpleBaseline.regression_baseline()
    SimpleBaseline.classification_baseline()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("✓ Always split data before preprocessing")
    print("✓ Fit scalers/transformers only on training data")
    print("✓ Use appropriate metrics for your problem")
    print("✓ Start with simple baselines")
    print("✓ Use cross-validation for reliable estimates")
    print("="*70 + "\n")
