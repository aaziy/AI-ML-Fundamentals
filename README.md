# AI Assignment 02: Complete AI/ML Fundamentals Guide

A comprehensive guide to Artificial Intelligence and Machine Learning concepts, algorithms, and practical implementations. This repository covers machine learning fundamentals, supervised and unsupervised learning, neural networks, and real-world applications.

**Last Updated:** May 2026  
**Author:** Muhammad Aziq Rauf  
**GitHub:** [aaziy/AI-Assignment-02](https://github.com/aaziy/AI-Assignment-02)

---

## 📚 Table of Contents

1. [AI/ML Fundamentals](#ai-ml-fundamentals)
2. [Machine Learning Types](#machine-learning-types)
3. [Supervised Learning](#supervised-learning)
4. [Unsupervised Learning](#unsupervised-learning)
5. [Neural Networks & Deep Learning](#neural-networks--deep-learning)
6. [Model Evaluation & Metrics](#model-evaluation--metrics)
7. [Common Algorithms](#common-algorithms)
8. [Best Practices](#best-practices)
9. [Practical Implementation Patterns](#practical-implementation-patterns)
10. [Interview Questions](#interview-questions)
11. [Learning Path](#learning-path)

---

## AI/ML Fundamentals

### What is Artificial Intelligence?

**Artificial Intelligence (AI)** refers to computer systems designed to perform tasks that typically require human intelligence. These include:

- **Visual perception** - Computer vision, image recognition
- **Speech recognition** - Understanding spoken language
- **Decision making** - Strategic planning, game playing
- **Language translation** - Converting between languages
- **Natural language processing** - Understanding and generating text

### What is Machine Learning?

**Machine Learning (ML)** is a subset of AI where systems learn and improve from experience without being explicitly programmed. Instead of following hardcoded rules, ML systems identify patterns in data.

```python
# Traditional Programming vs Machine Learning

# ❌ Traditional Programming
def classify_email(email_text):
    if "free money" in email_text:
        return "spam"
    elif "viagra" in email_text:
        return "spam"
    else:
        return "not spam"

# ✓ Machine Learning
model = train_model(training_data, training_labels)
prediction = model.predict(email_text)  # Learn from patterns
```

### Key Concepts

#### 1. **Training Data**
The dataset used to teach a machine learning model. Should be:
- Representative of real-world scenarios
- Sufficient in quantity (typically 1000+ examples)
- Balanced (roughly equal samples per class)
- Well-labeled (correct target values)

```python
# Example: Training data for house price prediction
training_data = [
    {"sqft": 2000, "bedrooms": 3, "price": 300000},
    {"sqft": 2500, "bedrooms": 4, "price": 400000},
    {"sqft": 1500, "bedrooms": 2, "price": 200000},
    # ... more examples
]
```

#### 2. **Features**
Input variables used to make predictions. Selection is crucial.

```python
# Features vs Labels
features = ["sqft", "bedrooms", "bathrooms", "age"]
labels = ["price"]

# Good features: correlated with output, independent, meaningful
# Bad features: irrelevant, redundant, noisy
```

#### 3. **Labels/Targets**
The output values the model should predict. Obtained from:
- Labeled datasets
- Domain experts
- Historical data
- Manual annotation

#### 4. **Overfitting and Underfitting**

**Overfitting** occurs when a model learns noise and irrelevant patterns:
```
Training accuracy: 99%
Test accuracy: 60%
→ Model memorized training data, doesn't generalize
```

**Underfitting** occurs when a model is too simple:
```
Training accuracy: 60%
Test accuracy: 62%
→ Model is too simple to capture patterns
```

**Solution:** Train with proper complexity, use validation sets, regularization

#### 5. **Bias-Variance Tradeoff**

- **High Bias:** Model is too simple, underfits data
- **High Variance:** Model is too complex, overfits data
- **Goal:** Balance bias and variance for generalization

```python
# Complexity vs Performance
# Low complexity → High bias, low variance
# High complexity → Low bias, high variance
# Optimal: Balance both
```

### Data Preprocessing

Before training any model, prepare your data:

```python
# ✓ Complete Preprocessing Pipeline

1. Data Cleaning
   - Handle missing values (remove, impute, interpolate)
   - Fix inconsistencies (wrong formats, duplicates)
   - Detect and handle outliers

2. Data Transformation
   - Normalization: Scale to [0, 1] range
   - Standardization: Scale to mean 0, std 1
   - Encoding: Convert categorical to numerical

3. Feature Engineering
   - Create new features from existing ones
   - Combine features
   - Remove irrelevant features

4. Data Splitting
   - Training set: 70-80% (learn patterns)
   - Validation set: 10-15% (tune hyperparameters)
   - Test set: 10-15% (evaluate performance)

# Example
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## Machine Learning Types

### 1. Supervised Learning
Learning from labeled data with known outputs.

```
Input (Features) → Model → Output (Labels)
```

**When to use:** Prediction, regression, classification tasks

**Examples:** Email spam detection, house price prediction, image classification

### 2. Unsupervised Learning
Learning from unlabeled data to find hidden patterns.

```
Input (Features) → Model → Patterns/Clusters
```

**When to use:** Clustering, dimensionality reduction, anomaly detection

**Examples:** Customer segmentation, recommendation systems, data exploration

### 3. Semi-Supervised Learning
Learning from both labeled and unlabeled data.

```
Labeled Data (100) + Unlabeled Data (10000) → Model
```

**When to use:** Limited labeled data but abundant unlabeled data

**Examples:** Speech recognition, web content classification

### 4. Reinforcement Learning
Learning through interaction with environment and rewards.

```
Agent → Action → Environment → Reward → Agent learns
```

**When to use:** Game playing, robotics, optimization

**Examples:** AlphaGo, autonomous driving, robot control

---

## Supervised Learning

### Regression

**Goal:** Predict continuous numerical values

```
Input: House features (sqft, bedrooms)
Output: House price (continuous value like $250000.50)
```

#### Common Regression Algorithms

1. **Linear Regression**
   - Simplest model
   - Assumes linear relationship: y = mx + b
   - Fast, interpretable
   - Works well when relationship is linear

```python
# ✓ Linear Regression Implementation
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Formula: y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
# β values are learned from data
```

2. **Polynomial Regression**
   - Fits non-linear relationships
   - Higher degree = more complex curve
   - Risk of overfitting with high degrees

```python
# ✓ Polynomial Regression
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_train)
model = LinearRegression()
model.fit(X_poly, y_train)
```

3. **Support Vector Regression (SVR)**
   - Handles non-linear relationships
   - Robust to outliers
   - Good for high-dimensional data

4. **Decision Tree Regression**
   - Non-parametric
   - Easy to interpret
   - Can overfit easily

5. **Random Forest Regression**
   - Ensemble method (multiple trees)
   - More robust than single tree
   - Better generalization

#### Regression Metrics

```python
from sklearn.metrics import mean_squared_error, r2_score

# Mean Squared Error (MSE)
mse = mean_squared_error(y_true, y_pred)
# Lower is better, penalizes large errors

# Root Mean Squared Error (RMSE)
rmse = np.sqrt(mse)
# Same units as target, easier to interpret

# Mean Absolute Error (MAE)
mae = mean_absolute_error(y_true, y_pred)
# Average absolute error, less sensitive to outliers

# R² Score (Coefficient of Determination)
r2 = r2_score(y_true, y_pred)
# Range: 0 to 1, higher is better
# Percentage of variance explained
```

### Classification

**Goal:** Predict categorical values (classes)

```
Input: Tumor features
Output: Class (Benign or Malignant)
```

#### Common Classification Algorithms

1. **Logistic Regression**
   - Despite name, used for classification
   - Binary or multi-class
   - Outputs probability

```python
# ✓ Logistic Regression
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)  # [0.2, 0.8]
predictions = model.predict(X_test)  # 1 or 0
```

2. **Decision Trees**
   - Ask yes/no questions recursively
   - Easy to understand and visualize
   - Risk of overfitting

3. **Random Forest**
   - Ensemble of decision trees
   - Votes for final prediction
   - More robust and generalizes better

4. **Support Vector Machines (SVM)**
   - Finds optimal separation boundary
   - Works well in high dimensions
   - Good for binary classification

5. **Naive Bayes**
   - Based on Bayes' theorem
   - Assumes feature independence
   - Fast and good baseline

```python
# ✓ Naive Bayes
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

6. **K-Nearest Neighbors (KNN)**
   - Simple: look at K nearest neighbors
   - Non-parametric
   - Computationally expensive for large datasets

```python
# ✓ K-Nearest Neighbors
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

7. **Gradient Boosting**
   - Builds trees sequentially
   - Each tree corrects previous errors
   - Excellent performance, prone to overfitting

#### Classification Metrics

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

# Accuracy: Correct predictions / Total predictions
accuracy = accuracy_score(y_true, y_pred)
# Good for balanced datasets

# Precision: True Positives / (True Positives + False Positives)
precision = precision_score(y_true, y_pred)
# "Of predicted positives, how many are correct?"
# Important when false positives are costly

# Recall (Sensitivity): True Positives / (True Positives + False Negatives)
recall = recall_score(y_true, y_pred)
# "Of actual positives, how many did we find?"
# Important when false negatives are costly

# F1 Score: Harmonic mean of precision and recall
f1 = f1_score(y_true, y_pred)
# Balance between precision and recall

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
#       Predicted
#       Neg  Pos
# Actual
# Neg   [TN]  [FP]
# Pos   [FN]  [TP]

# ROC-AUC: Area under receiver operating characteristic curve
auc = roc_auc_score(y_true, y_pred_proba)
# Threshold-independent performance metric
```

#### Handling Imbalanced Data

When classes have unequal representation:

```python
# Problem: 95% class A, 5% class B
# Model predicts all class A → 95% accuracy but useless

# Solutions:
# 1. Resampling
from imblearn.over_sampling import RandomOverSampler
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(X_train, y_train)

# 2. Class weights
model = LogisticRegression(class_weight='balanced')

# 3. Different threshold
# Default threshold is 0.5, adjust based on requirements

# 4. Use appropriate metrics
# Precision, recall, F1 better than accuracy for imbalanced data
```

---

## Unsupervised Learning

### Clustering

**Goal:** Group similar data points together

```python
# Example: Customer segmentation
# Input: Customer purchase history, demographics
# Output: Customer clusters (segments)
```

#### K-Means Clustering

Simple and effective clustering algorithm:

```python
# ✓ K-Means Implementation
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

# Algorithm:
# 1. Initialize K random centroids
# 2. Assign points to nearest centroid
# 3. Update centroid as mean of assigned points
# 4. Repeat 2-3 until convergence
```

**How to choose K:**

```python
# Elbow Method: Plot inertia vs K
inertias = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
# Look for "elbow" in plot

# Silhouette Score: Measure of cluster separation
from sklearn.metrics import silhouette_score
score = silhouette_score(X, labels)
# Range: -1 to 1, higher is better
```

#### Hierarchical Clustering

Creates a tree of clusters:

```python
# ✓ Hierarchical Clustering
from sklearn.cluster import AgglomerativeClustering

model = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = model.fit_predict(X)

# Linkage methods:
# - 'ward': Minimizes variance (most common)
# - 'complete': Maximum distance between clusters
# - 'average': Average distance between clusters
# - 'single': Minimum distance between clusters
```

#### DBSCAN (Density-Based Clustering)

Finds clusters of arbitrary shape:

```python
# ✓ DBSCAN
from sklearn.cluster import DBSCAN

model = DBSCAN(eps=0.3, min_samples=10)
labels = model.fit_predict(X)

# Advantages:
# - Finds arbitrary-shaped clusters
# - Identifies outliers as noise (label -1)
# - No need to specify number of clusters

# Parameters:
# - eps: Radius of neighborhood
# - min_samples: Points in neighborhood to form cluster
```

### Dimensionality Reduction

**Goal:** Reduce number of features while preserving information

#### Principal Component Analysis (PCA)

```python
# ✓ PCA Implementation
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# What it does:
# 1. Find directions of maximum variance
# 2. Project data onto these directions
# 3. Discard less important directions

# Explained variance
explained_variance = pca.explained_variance_ratio_
cumsum = np.cumsum(explained_variance)
# Choose components that explain ~95% variance
```

**When to use:**
- Visualizing high-dimensional data
- Reducing computational cost
- Removing noise (correlated features)

#### t-SNE (t-Distributed Stochastic Neighbor Embedding)

```python
# ✓ t-SNE for Visualization
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, random_state=42)
X_embedded = tsne.fit_transform(X)
# Plot X_embedded for beautiful visualizations
```

### Anomaly Detection

**Goal:** Identify outliers or unusual data points

```python
# ✓ Isolation Forest
from sklearn.ensemble import IsolationForest

model = IsolationForest(contamination=0.1)  # 10% are anomalies
anomalies = model.fit_predict(X)
# Returns: 1 (normal) or -1 (anomaly)
```

---

## Neural Networks & Deep Learning

### Basic Concepts

**Artificial Neuron** (similar to brain neuron):

```
Input₁ ─┐
        ├─→ Weighted Sum → Activation Function → Output
Input₂ ─┤
        └─ Weights adjusted during learning
```

### Neural Network Architecture

```
Input Layer → Hidden Layer(s) → Output Layer
   (3 neurons)  (4, 3 neurons)  (2 neurons)
```

### Activation Functions

Functions that introduce non-linearity:

```python
# Sigmoid: S-shaped, output [0, 1]
sigmoid(x) = 1 / (1 + e^(-x))
# Good for binary classification

# ReLU (Rectified Linear Unit): max(0, x)
relu(x) = max(0, x)
# Good for hidden layers, helps train deep networks

# Tanh: S-shaped, output [-1, 1]
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
# Similar to sigmoid but stronger

# Softmax: Multi-class classification output
softmax(xi) = e^xi / Σ(e^xj)
# Outputs probability distribution
```

### Training Neural Networks

#### Forward Pass

```python
# Calculate predictions
hidden_layer = activation(input @ weights_1)
output = activation(hidden_layer @ weights_2)
```

#### Backpropagation

Algorithm to compute gradients and update weights:

```python
# 1. Calculate loss (error)
loss = mean_squared_error(predictions, targets)

# 2. Compute gradients (chain rule)
dW = gradient of loss with respect to weights

# 3. Update weights (gradient descent)
weights = weights - learning_rate * dW

# Repeat until convergence
```

#### Learning Rate

Controls step size of weight updates:

```
Too small learning rate:
  ✓ More stable
  ✗ Very slow convergence

Too large learning rate:
  ✓ Fast convergence
  ✗ May diverge, miss optimal point

Optimal: Usually 0.001 to 0.1
```

### Deep Learning with Keras

```python
# ✓ Building a Deep Neural Network
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(28, 28)),
    layers.Dropout(0.2),  # Prevent overfitting
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')  # Output layer
])

model.compile(
    optimizer='adam',  # Adaptive learning rate
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)
```

### Convolutional Neural Networks (CNN)

For image processing:

```python
# ✓ CNN for Image Classification
model = keras.Sequential([
    # Convolutional layer: Learn filters
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),  # Reduce spatial dimensions
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Flatten and dense layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
```

### Recurrent Neural Networks (RNN)

For sequential data (text, time series):

```python
# ✓ RNN/LSTM for Sequence Prediction
model = keras.Sequential([
    # LSTM: Long Short-Term Memory (better than basic RNN)
    layers.LSTM(128, return_sequences=True, input_shape=(seq_len, features)),
    layers.Dropout(0.2),
    layers.LSTM(64),
    layers.Dense(10, activation='softmax')
])
```

---

## Model Evaluation & Metrics

### Cross-Validation

Evaluate model performance reliably:

```python
# ✓ K-Fold Cross-Validation
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)
# cv=5: Split data into 5 folds, train/test 5 times
# Returns 5 scores, average for final score

print(f"Accuracy: {scores.mean():.2f} (+/- {scores.std():.2f})")

# Advantages:
# - Uses all data for training and testing
# - More reliable estimate of performance
# - Detects overfitting better
```

### Hyperparameter Tuning

Finding optimal algorithm parameters:

```python
# ✓ Grid Search
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance']
}

grid_search = GridSearchCV(
    KNeighborsClassifier(), param_grid, cv=5
)
grid_search.fit(X_train, y_train)

print(f"Best params: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_}")

# ✓ Random Search (faster for large param spaces)
from sklearn.model_selection import RandomizedSearchCV

random_search = RandomizedSearchCV(
    KNeighborsClassifier(), param_grid, cv=5, n_iter=10
)
```

### Learning Curves

Diagnose overfitting/underfitting:

```python
# ✓ Plot Learning Curves
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10)
)

# If gap between training and validation:
# - Large gap: Overfitting (high variance)
# - Both low: Underfitting (high bias)
# - Small gap: Good generalization
```

---

## Common Algorithms

### Naive Bayes Classification

Based on Bayes' Theorem:

```
P(Class|Features) = P(Features|Class) × P(Class) / P(Features)

Example: Spam email detection
P(Spam|"free money") = P("free money"|Spam) × P(Spam) / P("free money")

If high, classify as spam
```

### Support Vector Machines (SVM)

Finds optimal decision boundary:

```python
# ✓ SVM Implementation
from sklearn.svm import SVC

# Linear kernel for linearly separable data
model = SVC(kernel='linear')

# RBF kernel for non-linear data
model = SVC(kernel='rbf', gamma='scale')

# C parameter: Trade-off between margin width and misclassification
# Higher C: Fits training data closely (may overfit)
# Lower C: Wider margin (may underfit)
model = SVC(C=1.0)
```

### Ensemble Methods

Combine multiple models for better performance:

```python
# ✓ Voting Classifier
from sklearn.ensemble import VotingClassifier

clf1 = LogisticRegression()
clf2 = RandomForestClassifier()
clf3 = SVC()

voting_clf = VotingClassifier(
    estimators=[('lr', clf1), ('rf', clf2), ('svc', clf3)],
    voting='hard'  # 'hard' for majority vote, 'soft' for average probability
)

voting_clf.fit(X_train, y_train)
predictions = voting_clf.predict(X_test)

# Advantages:
# - Better generalization
# - More robust
# - Reduces variance and bias
```

### Gradient Boosting

Sequential ensemble learning:

```python
# ✓ Gradient Boosting
from sklearn.ensemble import GradientBoostingClassifier

model = GradientBoostingClassifier(
    n_estimators=100,        # Number of boosting rounds
    learning_rate=0.1,        # Step size shrinkage
    max_depth=3,              # Tree depth
    min_samples_split=2       # Samples to split node
)

model.fit(X_train, y_train)

# XGBoost: Optimized gradient boosting (faster, better performance)
import xgboost as xgb
model = xgb.XGBClassifier()
```

---

## Best Practices

### 1. Start Simple

```python
# ❌ WRONG: Start with complex deep learning
model = build_complex_cnn()

# ✓ CORRECT: Start with simple baseline
model = LogisticRegression()  # Fast, interpretable
score = evaluate(model)
# Then increase complexity if needed
```

### 2. Feature Engineering Over Complex Models

```python
# ❌ WRONG: Use complex model with poor features
complex_model.fit(raw_features, labels)

# ✓ CORRECT: Spend time on good features
engineered_features = create_features(raw_data)
simple_model.fit(engineered_features, labels)
# Often better performance with simpler model
```

### 3. Validate on Unseen Data

```python
# ❌ WRONG: Evaluate on training data
train_error = evaluate(model, X_train, y_train)

# ✓ CORRECT: Use proper validation split
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
test_error = evaluate(model, X_test, y_test)
```

### 4. Handle Missing Data Properly

```python
# ❌ WRONG: Ignore missing values
model.fit(X_with_NaNs, y)

# ✓ CORRECT: Handle missing data
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='mean')  # or 'median', 'most_frequent'
X_imputed = imputer.fit_transform(X_train)
```

### 5. Scale/Normalize Features

```python
# ❌ WRONG: Use raw features with different scales
# Feature 1: [0, 1] thousand dollars
# Feature 2: [0, 100000] millimeters

# ✓ CORRECT: Normalize features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
```

### 6. Monitor Training Progress

```python
# ✓ Watch for overfitting
import matplotlib.pyplot as plt

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()

# If validation loss increases while training decreases: OVERFITTING
# Solution: Early stopping, regularization, more data
```

### 7. Use Proper Random Seeds

```python
# ✓ Reproducible results
import random
import numpy as np
from sklearn.utils import check_random_state

random.seed(42)
np.random.seed(42)

model = RandomForestClassifier(random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
```

### 8. Document and Version Control

```python
# ✓ Track experiments
import json

experiment = {
    "date": "2026-05-21",
    "model": "RandomForest",
    "hyperparameters": {"n_estimators": 100, "max_depth": 10},
    "metrics": {"accuracy": 0.92, "f1": 0.89},
    "notes": "Used 80/20 train/test split"
}

with open("experiments.json", "w") as f:
    json.dump(experiment, f)
```

---

## Practical Implementation Patterns

### Pattern 1: Complete Classification Pipeline

```python
# ✓ End-to-end classification workflow
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100))
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import classification_report
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Make predictions
new_predictions = pipeline.predict([[2.3, 5.1, 0.2]])
```

### Pattern 2: Model Comparison

```python
# ✓ Compare multiple models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'SVM': SVC()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    results[name] = score
    print(f"{name}: {score:.4f}")

best_model = max(results, key=results.get)
print(f"Best: {best_model}")
```

### Pattern 3: Feature Importance Analysis

```python
# ✓ Understand which features matter
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Get importance
importance = model.feature_importances_
features = X_train.columns

# Sort by importance
indices = np.argsort(importance)[::-1]
for i, idx in enumerate(indices[:10]):
    print(f"{i+1}. {features[idx]}: {importance[idx]:.4f}")

# Plot
import matplotlib.pyplot as plt
plt.barh(features[indices][:10], importance[indices][:10])
plt.xlabel('Importance')
plt.show()
```

### Pattern 4: Handling Imbalanced Classification

```python
# ✓ Complete imbalanced data pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# Combine resampling with model
pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# Evaluate with appropriate metrics
from sklearn.metrics import f1_score, precision_recall_curve
f1 = f1_score(y_test, y_pred)
print(f"F1 Score: {f1:.4f}")
```

### Pattern 5: Time Series Prediction

```python
# ✓ LSTM for sequence prediction
import numpy as np
from tensorflow import keras

# Prepare sequential data
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

X, y = create_sequences(time_series_data, seq_length=30)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Build LSTM model
model = keras.Sequential([
    keras.layers.LSTM(50, activation='relu', input_shape=(30, 1)),
    keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=50, batch_size=32)

# Predict
predictions = model.predict(X_test)
```

---

## Interview Questions

### Conceptual Questions

**1. Explain bias-variance tradeoff**

✓ **Answer:**
- **Bias:** Error from oversimplified model (underfitting)
- **Variance:** Error from model being too complex (overfitting)
- Tradeoff: Can't minimize both simultaneously
- Solution: Find balance using cross-validation, regularization

**2. What's the difference between training and test error?**

✓ **Answer:**
- **Training Error:** Error on data used to train model
- **Test Error:** Error on unseen data
- If training error << test error: Overfitting
- Goal: Minimize test error (generalization)

**3. Explain overfitting with an example**

✓ **Answer:**
```
Model memorizes training data instead of learning patterns
Example: Polynomial regression degree too high
- Training error: 0.001 (perfect fit to training data)
- Test error: 0.5 (poor performance on unseen data)
Solution: Lower degree, regularization, more training data
```

**4. What's the difference between classification and regression?**

✓ **Answer:**
- **Classification:** Predict discrete categories (email: spam/not spam)
- **Regression:** Predict continuous values (house price: $250000)
- Classification metrics: Accuracy, precision, recall, F1
- Regression metrics: MSE, RMSE, MAE, R²

**5. Explain cross-validation and why it's important**

✓ **Answer:**
- Divide data into K folds
- Train K models, each using different fold for testing
- Average scores for final performance estimate
- Important because: More reliable, detects overfitting, uses all data

### Implementation Questions

**6. How would you handle missing data?**

✓ **Answer:**
```python
# Options:
# 1. Remove rows with missing values (loses data)
df.dropna()

# 2. Impute with mean/median/mode
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# 3. Forward/backward fill (time series)
df.fillna(method='ffill')

# Best choice depends on:
# - Amount of missing data
# - Type of data (numeric, categorical)
# - Reason for missing (random, systematic)
```

**7. How would you handle imbalanced data (95% class A, 5% class B)?**

✓ **Answer:**
```python
# 1. Resampling
from imblearn.over_sampling import RandomOverSampler
ros = RandomOverSampler()
X_balanced, y_balanced = ros.fit_resample(X, y)

# 2. Class weights
model = LogisticRegression(class_weight='balanced')

# 3. Different threshold
y_pred = (model.predict_proba(X)[:, 1] > 0.3).astype(int)

# 4. Appropriate metrics
# Use F1, precision, recall instead of accuracy
```

**8. How would you evaluate a classification model?**

✓ **Answer:**
```python
# Multiple metrics needed:
# - Accuracy: Overall correct predictions
# - Precision: Of predicted positives, how many correct?
# - Recall: Of actual positives, how many found?
# - F1: Harmonic mean of precision and recall
# - ROC-AUC: Performance at all thresholds
# - Confusion matrix: See all error types

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
```

**9. Explain regularization and when to use it**

✓ **Answer:**
- Adds penalty for model complexity
- Prevents overfitting by discouraging large weights

```python
# L1 Regularization (Lasso): penalty = lambda * |weight|
# - Forces some weights to zero (feature selection)
# - Use when many irrelevant features

# L2 Regularization (Ridge): penalty = lambda * weight²
# - Shrinks weights proportionally
# - Use for general regularization

# Lambda: Higher = more regularization
model = LogisticRegression(penalty='l2', C=1.0)  # C = 1/lambda
```

**10. What's the curse of dimensionality?**

✓ **Answer:**
- More features → Exponentially more training data needed
- Data becomes sparse in high dimensions
- Model performance degrades
- Solution: Feature selection, dimensionality reduction (PCA)

---

## Learning Path

### Beginner (Weeks 1-2)

```
Week 1:
- ML fundamentals (supervised/unsupervised)
- Linear regression
- Logistic regression
- Basic evaluation metrics

Week 2:
- Decision trees
- K-Nearest Neighbors
- Data preprocessing
- Train/test split, cross-validation
```

### Intermediate (Weeks 3-4)

```
Week 3:
- Ensemble methods (Random Forest)
- SVM
- Naive Bayes
- Feature engineering and selection

Week 4:
- Unsupervised learning (clustering, PCA)
- Neural networks basics
- Hyperparameter tuning
- Model selection and evaluation
```

### Advanced (Weeks 5-6)

```
Week 5:
- Deep learning (CNNs, RNNs)
- Advanced architectures (ResNet, BERT)
- Transfer learning
- Model optimization

Week 6:
- Specialized domains (NLP, Computer Vision, Time Series)
- Production deployment
- Model monitoring and updates
- Ethics in AI
```

### Hands-On Projects

1. **Iris Flower Classification** (Beginner)
   - Simple dataset, multiple algorithms
   - Classification fundamentals

2. **House Price Prediction** (Beginner)
   - Regression, feature engineering
   - Real-world data

3. **Customer Segmentation** (Intermediate)
   - Clustering, exploratory analysis
   - Business applications

4. **Sentiment Analysis** (Intermediate)
   - NLP, text processing
   - Deep learning basics

5. **Image Classification** (Advanced)
   - CNN, computer vision
   - Transfer learning with pretrained models

6. **Stock Price Prediction** (Advanced)
   - Time series, LSTM
   - Financial applications

---

## Common Mistakes and Solutions

### ❌ Mistake 1: Data Leakage

```python
# ❌ WRONG: Normalize before splitting
X_normalized = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_normalized)

# ✓ CORRECT: Split then normalize
X_train, X_test = train_test_split(X)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)  # Fit only on training data
```

### ❌ Mistake 2: Ignoring Class Imbalance

```python
# ❌ WRONG: Use accuracy for imbalanced data
accuracy = (y_pred == y_test).mean()  # 95% with all predictions = negative class

# ✓ CORRECT: Use F1, precision, recall
f1 = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
```

### ❌ Mistake 3: Not Setting Random Seeds

```python
# ❌ WRONG: Results vary between runs
model = RandomForestClassifier()

# ✓ CORRECT: Set seeds for reproducibility
import random
import numpy as np
random.seed(42)
np.random.seed(42)
model = RandomForestClassifier(random_state=42)
```

### ❌ Mistake 4: Over-engineering Features

```python
# ❌ WRONG: Create hundreds of features
engineered_features = create_all_possible_combinations(features)

# ✓ CORRECT: Start simple, add features based on analysis
simple_features = original_features
# Analyze correlation, importance
# Add only meaningful features
```

### ❌ Mistake 5: Not Understanding Your Data

```python
# ❌ WRONG: Jump to modeling
model = RandomForestClassifier()
model.fit(X, y)

# ✓ CORRECT: Exploratory Data Analysis first
df.head()           # See structure
df.describe()       # Understand distributions
df.isnull().sum()   # Check missing values
df.corr()           # Feature correlations
# Then model appropriately
```

---

## Resources and Tools

### Libraries

- **Scikit-Learn:** General ML (classification, regression, clustering)
- **TensorFlow/Keras:** Deep learning
- **PyTorch:** Deep learning (alternative to TensorFlow)
- **XGBoost:** Gradient boosting
- **Pandas:** Data manipulation
- **NumPy:** Numerical computing
- **Matplotlib/Seaborn:** Visualization

### Datasets

- **UCI Machine Learning Repository:** Classic datasets
- **Kaggle:** Competitions and datasets
- **Google Dataset Search:** Find publicly available datasets
- **Scikit-Learn Datasets:** Built-in example datasets

### Learning Resources

- **"Hands-On Machine Learning" book:** Practical guide
- **Fast.ai:** Practical deep learning course
- **Andrew Ng's ML course:** Foundational concepts
- **Kaggle competitions:** Real-world practice

---

## Summary

Machine Learning is a powerful tool for solving real-world problems. Key takeaways:

1. **Start simple** - Use baseline models first
2. **Understand your data** - EDA is crucial
3. **Proper validation** - Don't evaluate on training data
4. **Feature engineering** - Often matters more than algorithm
5. **Balance complexity** - Avoid overfitting and underfitting
6. **Experiment systematically** - Document and track changes
7. **Think about the problem** - Consider domain knowledge and ethics

Remember: **A great machine learning solution = Good understanding + Clean data + Appropriate algorithm + Proper evaluation**

---

## Conclusion

This guide covers essential AI/ML concepts, algorithms, and best practices. The provided Python implementations demonstrate correct patterns and common mistakes to avoid.

For more information and updates, visit: [GitHub Repository](https://github.com/aaziy/AI-Assignment-02)

**Happy Learning! 🚀**

---

**License:** MIT  
**Last Updated:** May 2026  
**Maintained by:** Muhammad Aziq Rauf
