"""
AI Assignment 02: Supervised Learning
Regression and Classification algorithms with practical examples

Topics:
- Linear and Polynomial Regression
- Logistic Regression for Classification
- Decision Trees and Random Forests
- Support Vector Machines
- Model comparison and selection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine, make_classification, make_regression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report
)

# Regression algorithms
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# ============================================================================
# 1. REGRESSION ALGORITHMS
# ============================================================================

class RegressionDemo:
    """✓ Complete regression examples"""
    
    @staticmethod
    def linear_regression():
        """✓ Linear Regression: simplest model"""
        print("\n" + "="*70)
        print("LINEAR REGRESSION")
        print("="*70)
        
        # Generate synthetic data
        X, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Slope (coefficient): {model.coef_[0]:.4f}")
        print(f"Intercept: {model.intercept_:.4f}")
        print(f"Equation: y = {model.coef_[0]:.4f}*x + {model.intercept_:.4f}")
        print(f"\nMSE: {mse:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        return model, X_train, X_test, y_train, y_test
    
    @staticmethod
    def polynomial_regression():
        """✓ Polynomial Regression: fits curves"""
        print("\n" + "="*70)
        print("POLYNOMIAL REGRESSION")
        print("="*70)
        
        # Generate non-linear data
        np.random.seed(42)
        X = np.array([[i] for i in range(20)])
        y = X.ravel()**2 + np.random.randn(20) * 50
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Create polynomial features
        poly = PolynomialFeatures(degree=2)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        
        # Train on polynomial features
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        y_pred = model.predict(X_test_poly)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Polynomial degree: 2")
        print(f"Features: {poly.get_feature_names_out()}")
        print(f"R² Score: {r2:.4f}")
        print("✓ Captures non-linear relationships")
    
    @staticmethod
    def regularized_regression():
        """✓ Ridge and Lasso: prevent overfitting"""
        print("\n" + "="*70)
        print("REGULARIZED REGRESSION (Ridge & Lasso)")
        print("="*70)
        
        X, y = make_regression(n_samples=100, n_features=10, noise=5, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Normalize features (important for regularization)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge (L2)': Ridge(alpha=1.0),
            'Lasso (L1)': Lasso(alpha=0.1)
        }
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_r2 = model.score(X_train, y_train)
            test_r2 = model.score(X_test, y_test)
            
            num_zero = np.sum(model.coef_ == 0) if hasattr(model, 'coef_') else 0
            
            print(f"\n{name}:")
            print(f"  Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
            print(f"  Gap: {(train_r2 - test_r2):.4f}")
            if num_zero > 0:
                print(f"  Features eliminated: {num_zero}")
    
    @staticmethod
    def tree_based_regression():
        """✓ Decision Trees and Random Forests"""
        print("\n" + "="*70)
        print("TREE-BASED REGRESSION")
        print("="*70)
        
        X, y = make_regression(n_samples=200, n_features=5, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        models = {
            'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
            'Random Forest': RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=42)
        }
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_r2 = model.score(X_train, y_train)
            test_r2 = model.score(X_test, y_test)
            
            print(f"\n{name}:")
            print(f"  Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                print(f"  Top feature importance: {importances.max():.4f}")

# ============================================================================
# 2. CLASSIFICATION ALGORITHMS
# ============================================================================

class ClassificationDemo:
    """✓ Complete classification examples"""
    
    @staticmethod
    def logistic_regression():
        """✓ Logistic Regression: simple and interpretable"""
        print("\n" + "="*70)
        print("LOGISTIC REGRESSION")
        print("="*70)
        
        X, y = make_classification(n_samples=200, n_features=4, n_informative=3,
                                   n_redundant=1, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Normalize features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        print(f"Coefficients: {model.coef_[0]}")
        print(f"Intercept: {model.intercept_[0]:.4f}")
        print(f"\nPrediction probabilities (first 5):")
        print(y_proba[:5])
        print("✓ Outputs probability of each class")
    
    @staticmethod
    def decision_tree_classifier():
        """✓ Decision Tree: Easy to interpret"""
        print("\n" + "="*70)
        print("DECISION TREE CLASSIFIER")
        print("="*70)
        
        iris = load_iris()
        X, y = iris.data, iris.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Try different depths
        for depth in [2, 5, 10]:
            model = DecisionTreeClassifier(max_depth=depth, random_state=42)
            model.fit(X_train, y_train)
            
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            print(f"\nDepth {depth}:")
            print(f"  Train accuracy: {train_acc:.4f}, Test accuracy: {test_acc:.4f}")
            print(f"  Gap: {(train_acc - test_acc):.4f}")
            
            if depth == 5:
                print(f"  Tree depth: {model.get_depth()}")
                print(f"  Leaf count: {model.get_n_leaves()}")
    
    @staticmethod
    def ensemble_classifiers():
        """✓ Ensemble Methods: Multiple models voting"""
        print("\n" + "="*70)
        print("ENSEMBLE CLASSIFICATION")
        print("="*70)
        
        X, y = make_classification(n_samples=300, n_features=10, n_informative=5,
                                   n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            y_pred = model.predict(X_test)
            f1 = f1_score(y_test, y_pred)
            
            print(f"\n{name}:")
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Test accuracy: {test_acc:.4f}")
            print(f"  F1 Score: {f1:.4f}")
    
    @staticmethod
    def svm_classifier():
        """✓ Support Vector Machine"""
        print("\n" + "="*70)
        print("SUPPORT VECTOR MACHINE (SVM)")
        print("="*70)
        
        X, y = make_classification(n_samples=200, n_features=4, n_informative=3,
                                   n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Must normalize for SVM
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        kernels = ['linear', 'rbf', 'poly']
        
        for kernel in kernels:
            model = SVC(kernel=kernel, degree=3, random_state=42)
            model.fit(X_train, y_train)
            
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            print(f"\nKernel: {kernel}")
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Test accuracy: {test_acc:.4f}")
            print(f"  Support vectors: {len(model.support_vectors_)}")
    
    @staticmethod
    def naive_bayes_classifier():
        """✓ Naive Bayes: Fast and effective"""
        print("\n" + "="*70)
        print("NAIVE BAYES CLASSIFIER")
        print("="*70)
        
        X, y = make_classification(n_samples=300, n_features=8, n_informative=5,
                                   n_classes=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        model = GaussianNB()
        model.fit(X_train, y_train)
        
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        
        print(f"Train accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        print("✓ Assumes feature independence")
        print("✓ Very fast training and prediction")
    
    @staticmethod
    def knn_classifier():
        """✓ K-Nearest Neighbors"""
        print("\n" + "="*70)
        print("K-NEAREST NEIGHBORS (KNN)")
        print("="*70)
        
        X, y = make_classification(n_samples=200, n_features=4, n_informative=3,
                                   n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Scale features (important for distance-based algorithms)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        print("Testing different k values:")
        for k in [3, 5, 7, 9]:
            model = KNeighborsClassifier(n_neighbors=k)
            model.fit(X_train, y_train)
            
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            
            print(f"\nk={k}:")
            print(f"  Train accuracy: {train_acc:.4f}")
            print(f"  Test accuracy: {test_acc:.4f}")

# ============================================================================
# 3. MODEL COMPARISON
# ============================================================================

class ModelComparison:
    """✓ Compare multiple models systematically"""
    
    @staticmethod
    def compare_classifiers():
        """✓ Compare all classifiers on same dataset"""
        print("\n" + "="*70)
        print("MODEL COMPARISON: ALL CLASSIFIERS")
        print("="*70)
        
        # Use real dataset
        wine = load_wine()
        X, y = wine.data, wine.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(),
            'Random Forest': RandomForestClassifier(n_estimators=100),
            'SVM': SVC(),
            'Naive Bayes': GaussianNB(),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        
        results = {}
        
        print("\nModel\t\t\tTrain Acc\tTest Acc\tGap")
        print("-" * 60)
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_acc = model.score(X_train, y_train)
            test_acc = model.score(X_test, y_test)
            gap = train_acc - test_acc
            
            results[name] = test_acc
            print(f"{name:20}\t{train_acc:.4f}\t\t{test_acc:.4f}\t\t{gap:.4f}")
        
        best_model = max(results, key=results.get)
        print(f"\n✓ Best model: {best_model} ({results[best_model]:.4f})")

# ============================================================================
# 4. HYPERPARAMETER TUNING
# ============================================================================

def hyperparameter_tuning_example():
    """✓ Grid Search for hyperparameter optimization"""
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING WITH GRID SEARCH")
    print("="*70)
    
    X, y = make_classification(n_samples=400, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 10],
        'min_samples_split': [2, 5, 10]
    }
    
    # Perform grid search
    base_model = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    # Evaluate best model
    best_model = grid_search.best_estimator_
    test_score = best_model.score(X_test, y_test)
    print(f"Test score: {test_score:.4f}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("SUPERVISED LEARNING: Regression & Classification")
    print("="*70)
    
    # Regression examples
    print("\n\n" + "REGRESSION ALGORITHMS".center(70))
    regression = RegressionDemo()
    regression.linear_regression()
    regression.polynomial_regression()
    regression.regularized_regression()
    regression.tree_based_regression()
    
    # Classification examples
    print("\n\n" + "CLASSIFICATION ALGORITHMS".center(70))
    classification = ClassificationDemo()
    classification.logistic_regression()
    classification.decision_tree_classifier()
    classification.ensemble_classifiers()
    classification.svm_classifier()
    classification.naive_bayes_classifier()
    classification.knn_classifier()
    
    # Model comparison
    ModelComparison.compare_classifiers()
    
    # Hyperparameter tuning
    hyperparameter_tuning_example()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("✓ Start with simple models (Linear, Logistic)")
    print("✓ Normalize features for distance and gradient-based methods")
    print("✓ Use ensembles for better performance")
    print("✓ Compare multiple models on same dataset")
    print("✓ Tune hyperparameters with cross-validation")
    print("✓ Look for overfitting (large train/test gap)")
    print("="*70 + "\n")
