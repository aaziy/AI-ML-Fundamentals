"""
AI Assignment 02: Practical Implementation Patterns
Real-world machine learning patterns and complete pipelines

Topics:
- Complete end-to-end ML workflows
- Model persistence and deployment
- Feature engineering patterns
- Handling imbalanced data
- Cross-validation and evaluation
- Hyperparameter optimization
- Real-world case studies
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score, confusion_matrix
)
import joblib

# Handling imbalanced data
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ============================================================================
# 1. COMPLETE ML PIPELINE
# ============================================================================

class CompleteMLPipeline:
    """✓ End-to-end machine learning workflow"""
    
    @staticmethod
    def standard_pipeline():
        """✓ Standard ML pipeline from data to deployment"""
        print("\n" + "="*70)
        print("COMPLETE ML PIPELINE")
        print("="*70)
        
        # 1. Load and explore data
        print("\n1. LOAD AND EXPLORE DATA")
        print("-" * 40)
        
        X, y = make_classification(n_samples=500, n_features=10, n_informative=7,
                                  n_classes=2, random_state=42)
        
        print(f"Dataset shape: {X.shape}")
        print(f"Target distribution:")
        unique, counts = np.unique(y, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u}: {c} samples ({c/len(y)*100:.1f}%)")
        
        # 2. Split data
        print("\n2. TRAIN/TEST SPLIT")
        print("-" * 40)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # 3. Preprocess data
        print("\n3. DATA PREPROCESSING")
        print("-" * 40)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        print("✓ Features standardized (mean=0, std=1)")
        
        # 4. Train model
        print("\n4. MODEL TRAINING")
        print("-" * 40)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        print("✓ Random Forest trained with 100 trees")
        
        # 5. Evaluate
        print("\n5. MODEL EVALUATION")
        print("-" * 40)
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC-AUC: {auc:.4f}")
        
        # 6. Save model
        print("\n6. MODEL PERSISTENCE")
        print("-" * 40)
        
        model_path = '/tmp/ml_model.pkl'
        joblib.dump(model, model_path)
        print(f"✓ Model saved to {model_path}")
        
        # 7. Load and use
        loaded_model = joblib.load(model_path)
        predictions = loaded_model.predict(X_test[:5])
        print(f"✓ Model loaded and ready for predictions")
        print(f"Sample predictions: {predictions}")

# ============================================================================
# 2. SCIKIT-LEARN PIPELINE
# ============================================================================

class ScikitLearnPipeline:
    """✓ Using scikit-learn Pipeline for cleaner code"""
    
    @staticmethod
    def basic_pipeline():
        """✓ Scikit-learn Pipeline combines preprocessing and modeling"""
        print("\n" + "="*70)
        print("SCIKIT-LEARN PIPELINE")
        print("="*70)
        
        X, y = make_classification(n_samples=500, n_features=10, n_informative=7,
                                  n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        # Train (scales training data, trains model)
        pipeline.fit(X_train, y_train)
        
        # Predict (scales test data with training stats, makes predictions)
        y_pred = pipeline.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Pipeline accuracy: {accuracy:.4f}")
        print("✓ Pipeline ensures data leakage prevention")
        
        return pipeline, X_test, y_test
    
    @staticmethod
    def pipeline_with_feature_engineering():
        """✓ Pipeline with feature transformation"""
        print("\n" + "="*70)
        print("PIPELINE WITH FEATURE ENGINEERING")
        print("="*70)
        
        from sklearn.preprocessing import PolynomialFeatures
        
        X, y = make_classification(n_samples=300, n_features=5, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, random_state=42
        )
        
        pipeline = Pipeline([
            ('poly_features', PolynomialFeatures(degree=2)),
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(max_iter=1000))
        ])
        
        pipeline.fit(X_train, y_train)
        accuracy = pipeline.score(X_test, y_test)
        
        print(f"Features before: {X_train.shape[1]}")
        print(f"Features after polynomial: {pipeline.named_steps['poly_features'].n_features_in_}")
        print(f"Accuracy with polynomial features: {accuracy:.4f}")

# ============================================================================
# 3. HANDLING IMBALANCED DATA
# ============================================================================

class ImbalancedDataHandling:
    """✓ Techniques for imbalanced classification"""
    
    @staticmethod
    def demonstrate_imbalance():
        """✓ Show effect of class imbalance"""
        print("\n" + "="*70)
        print("HANDLING IMBALANCED DATA")
        print("="*70)
        
        # Create highly imbalanced dataset
        X, y = make_classification(
            n_samples=1000, n_features=10, n_informative=7,
            weights=[0.99, 0.01],  # 99% class 0, 1% class 1
            random_state=42
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training data distribution:")
        unique, counts = np.unique(y_train, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u}: {c} samples ({c/len(y_train)*100:.1f}%)")
        
        # Baseline (no handling)
        print("\n1. WITHOUT HANDLING:")
        print("-" * 40)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred):.4f}")
        print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
        print("⚠️  Predicts all as majority class")
        
        # With class weights
        print("\n2. WITH CLASS WEIGHTS:")
        print("-" * 40)
        
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred):.4f}")
        print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
        print("✓ Better minority class detection")
        
        # With resampling (SMOTE)
        print("\n3. WITH SMOTE (SYNTHETIC MINORITY OVERSAMPLING):")
        print("-" * 40)
        
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
        
        print(f"After SMOTE: {sum(y_train_balanced == 0)} class 0, {sum(y_train_balanced == 1)} class 1")
        
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_balanced, y_train_balanced)
        
        y_pred = model.predict(X_test_scaled)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred):.4f}")
        print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
        print("✓ Synthetic samples created for minority class")

# ============================================================================
# 4. CROSS-VALIDATION
# ============================================================================

class CrossValidationDemo:
    """✓ Proper cross-validation techniques"""
    
    @staticmethod
    def stratified_kfold():
        """✓ StratifiedKFold for imbalanced data"""
        print("\n" + "="*70)
        print("STRATIFIED K-FOLD CROSS-VALIDATION")
        print("="*70)
        
        X, y = make_classification(n_samples=500, n_features=10, n_informative=7,
                                  weights=[0.8, 0.2], random_state=42)
        
        # Regular KFold might have skewed splits
        # StratifiedKFold maintains class distribution
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        model = RandomForestClassifier(random_state=42)
        scores = []
        
        print("\nFold\tTrain Distribution\t\tTest Distribution")
        print("-" * 70)
        
        fold = 1
        for train_idx, test_idx in skf.split(X, y):
            y_train_fold = y[train_idx]
            y_test_fold = y[test_idx]
            
            # Check distribution
            train_0 = sum(y_train_fold == 0) / len(y_train_fold)
            test_0 = sum(y_test_fold == 0) / len(y_test_fold)
            
            print(f"{fold}\tClass 0: {train_0:.2%}, Class 1: {1-train_0:.2%}\t" +
                  f"Class 0: {test_0:.2%}, Class 1: {1-test_0:.2%}")
            
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            
            scaler = StandardScaler()
            X_train_fold = scaler.fit_transform(X_train_fold)
            X_test_fold = scaler.transform(X_test_fold)
            
            model.fit(X_train_fold, y_train_fold)
            score = model.score(X_test_fold, y_test_fold)
            scores.append(score)
            
            fold += 1
        
        print(f"\nMean accuracy: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
        print("✓ Maintains class distribution in each fold")

# ============================================================================
# 5. HYPERPARAMETER OPTIMIZATION
# ============================================================================

class HyperparameterOptimization:
    """✓ Finding optimal hyperparameters"""
    
    @staticmethod
    def grid_search():
        """✓ Grid Search for hyperparameter tuning"""
        print("\n" + "="*70)
        print("HYPERPARAMETER OPTIMIZATION - GRID SEARCH")
        print("="*70)
        
        X, y = make_classification(n_samples=500, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Scale data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [3, 5, 10],
            'min_samples_split': [2, 5]
        }
        
        # Grid search
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=3,
            n_jobs=-1,
            verbose=0
        )
        
        print("Searching parameter space...")
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Evaluate on test set
        best_model = grid_search.best_estimator_
        test_score = best_model.score(X_test, y_test)
        print(f"Test score: {test_score:.4f}")
    
    @staticmethod
    def randomized_search():
        """✓ Randomized Search (faster for large spaces)"""
        print("\n" + "="*70)
        print("RANDOMIZED SEARCH")
        print("="*70)
        
        from sklearn.model_selection import RandomizedSearchCV
        
        X, y = make_classification(n_samples=500, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        param_dist = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [3, 5, 10, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        random_search = RandomizedSearchCV(
            RandomForestClassifier(random_state=42),
            param_dist,
            n_iter=10,  # Sample 10 combinations
            cv=3,
            n_jobs=-1,
            random_state=42
        )
        
        print("Searching parameter space (10 iterations)...")
        random_search.fit(X_train, y_train)
        
        print(f"Best parameters: {random_search.best_params_}")
        print(f"Best CV score: {random_search.best_score_:.4f}")
        print("✓ Much faster than Grid Search for large spaces")

# ============================================================================
# 6. REAL-WORLD CASE STUDY: BREAST CANCER DETECTION
# ============================================================================

class BreastCancerCaseStudy:
    """✓ Complete real-world ML project"""
    
    @staticmethod
    def run():
        """✓ Breast cancer diagnosis prediction"""
        print("\n" + "="*70)
        print("CASE STUDY: BREAST CANCER DIAGNOSIS")
        print("="*70)
        
        # Load data
        data = load_breast_cancer()
        X, y = data.data, data.target
        
        print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Target: {sum(y)} malignant, {len(y)-sum(y)} benign")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
        ])
        
        # Cross-validation
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
        
        print(f"\nCross-validation scores: {cv_scores}")
        print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        print(f"\nTest Set Performance:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred):.4f}")
        print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("PRACTICAL ML IMPLEMENTATION PATTERNS")
    print("="*70)
    
    # Complete pipeline
    CompleteMLPipeline.standard_pipeline()
    
    # Scikit-learn pipelines
    print("\n\n" + "SCIKIT-LEARN PIPELINES".center(70))
    ScikitLearnPipeline.basic_pipeline()
    ScikitLearnPipeline.pipeline_with_feature_engineering()
    
    # Imbalanced data
    print("\n\n" + "HANDLING IMBALANCED DATA".center(70))
    ImbalancedDataHandling.demonstrate_imbalance()
    
    # Cross-validation
    print("\n\n" + "CROSS-VALIDATION".center(70))
    CrossValidationDemo.stratified_kfold()
    
    # Hyperparameter optimization
    print("\n\n" + "HYPERPARAMETER OPTIMIZATION".center(70))
    HyperparameterOptimization.grid_search()
    HyperparameterOptimization.randomized_search()
    
    # Case study
    print("\n\n" + "REAL-WORLD CASE STUDY".center(70))
    BreastCancerCaseStudy.run()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("✓ Use pipelines to prevent data leakage")
    print("✓ Always scale features (except tree-based models)")
    print("✓ Use stratified cross-validation for imbalanced data")
    print("✓ Handle class imbalance with SMOTE or class weights")
    print("✓ Tune hyperparameters with cross-validation")
    print("✓ Use appropriate metrics (F1, AUC for imbalanced)")
    print("✓ Document and version control experiments")
    print("="*70 + "\n")
