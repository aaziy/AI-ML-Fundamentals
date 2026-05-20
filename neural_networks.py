"""
AI Assignment 02: Neural Networks & Deep Learning
Practical neural network implementations and training

Topics:
- Artificial Neurons and Perceptrons
- Multi-layer Neural Networks
- Activation Functions
- Forward and Backward Propagation
- Training with Keras/TensorFlow
- Convolutional Neural Networks (CNN)
- Recurrent Neural Networks (RNN/LSTM)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist

# ============================================================================
# 1. ACTIVATION FUNCTIONS
# ============================================================================

class ActivationFunctions:
    """✓ Common activation functions"""
    
    @staticmethod
    def sigmoid(x):
        """Sigmoid: outputs [0, 1]"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def relu(x):
        """ReLU: Rectified Linear Unit"""
        return np.maximum(0, x)
    
    @staticmethod
    def tanh(x):
        """Tanh: outputs [-1, 1]"""
        return np.tanh(x)
    
    @staticmethod
    def softmax(x):
        """Softmax: Multi-class probabilities"""
        x = x - np.max(x, axis=1, keepdims=True)  # Numerical stability
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    @staticmethod
    def visualize():
        """✓ Visualize activation functions"""
        print("\n" + "="*70)
        print("ACTIVATION FUNCTIONS")
        print("="*70)
        
        x = np.linspace(-5, 5, 100)
        
        print("\nActivation function properties:")
        print("Function\tOutput Range\tBest Used For")
        print("-" * 50)
        print("Sigmoid\t\t[0, 1]\t\tBinary classification")
        print("ReLU\t\t[0, ∞]\t\tHidden layers")
        print("Tanh\t\t[-1, 1]\t\tHidden layers (better than sigmoid)")
        print("Softmax\t\tProbabilities\tMulti-class output")
        
        print("\nKey insights:")
        print("✓ Sigmoid/Tanh: Slow training (vanishing gradient)")
        print("✓ ReLU: Fast training, solves vanishing gradient")
        print("✓ Softmax: Ensures outputs sum to 1 (probability)")

# ============================================================================
# 2. SIMPLE NEURAL NETWORK
# ============================================================================

class SimpleNeuralNetwork:
    """✓ Build neural network from scratch"""
    
    @staticmethod
    def basic_mlp():
        """✓ Multi-layer Perceptron"""
        print("\n" + "="*70)
        print("MULTI-LAYER PERCEPTRON (MLP)")
        print("="*70)
        
        # Generate synthetic data
        X, y = make_classification(n_samples=300, n_features=10, n_informative=5,
                                  n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Normalize
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Build model
        model = models.Sequential([
            layers.Dense(64, activation='relu', input_shape=(10,)),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Display architecture
        print("\nNetwork Architecture:")
        model.summary()
        
        # Train
        print("\nTraining...")
        history = model.fit(
            X_train, y_train,
            epochs=20,
            batch_size=16,
            validation_split=0.2,
            verbose=0
        )
        
        # Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Accuracy: {test_acc:.4f}")
        
        return model, X_test, y_test
    
    @staticmethod
    def activation_functions_demo():
        """Show different activation functions"""
        ActivationFunctions.visualize()

# ============================================================================
# 3. CONVOLUTIONAL NEURAL NETWORKS (CNN)
# ============================================================================

class CNNDemo:
    """✓ Convolutional Neural Networks for image processing"""
    
    @staticmethod
    def mnist_cnn():
        """✓ CNN for MNIST digit classification"""
        print("\n" + "="*70)
        print("CONVOLUTIONAL NEURAL NETWORK (CNN) - MNIST")
        print("="*70)
        
        # Load and prepare data
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        
        # Normalize
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension)
        X_train = X_train.reshape(-1, 28, 28, 1)
        X_test = X_test.reshape(-1, 28, 28, 1)
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        
        # Convert labels to categorical
        y_train = keras.utils.to_categorical(y_train, 10)
        y_test = keras.utils.to_categorical(y_test, 10)
        
        # Build CNN
        model = models.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.MaxPooling2D((2, 2)),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # Third convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        # Compile
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\nCNN Architecture:")
        model.summary()
        
        # Train on subset for demo
        print("\nTraining (using subset for speed)...")
        history = model.fit(
            X_train[:5000], y_train[:5000],
            epochs=5,
            batch_size=128,
            validation_split=0.2,
            verbose=0
        )
        
        # Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Accuracy: {test_acc:.4f}")
        print("✓ CNNs excel at image processing")
    
    @staticmethod
    def cnn_vs_mlp():
        """Compare CNN and MLP on image data"""
        print("\n" + "="*70)
        print("CNN VS MLP ON IMAGE DATA")
        print("="*70)
        
        # Load digits dataset
        digits = load_digits()
        X = digits.data / 16.0  # Normalize
        y = keras.utils.to_categorical(digits.target, 10)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # MLP (flatten input)
        mlp = models.Sequential([
            layers.Dense(128, activation='relu', input_shape=(64,)),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        mlp.compile(optimizer='adam', loss='categorical_crossentropy',
                   metrics=['accuracy'])
        
        # CNN (use 2D structure)
        X_train_cnn = X_train.reshape(-1, 8, 8, 1)
        X_test_cnn = X_test.reshape(-1, 8, 8, 1)
        
        cnn = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(8, 8, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        
        cnn.compile(optimizer='adam', loss='categorical_crossentropy',
                   metrics=['accuracy'])
        
        # Train both
        print("Training MLP...")
        mlp.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)
        mlp_acc = mlp.evaluate(X_test, y_test, verbose=0)[1]
        
        print("Training CNN...")
        cnn.fit(X_train_cnn, y_train, epochs=10, batch_size=32, verbose=0)
        cnn_acc = cnn.evaluate(X_test_cnn, y_test, verbose=0)[1]
        
        print(f"\nMLP Accuracy: {mlp_acc:.4f}")
        print(f"CNN Accuracy: {cnn_acc:.4f}")
        print(f"Improvement: {((cnn_acc - mlp_acc) / mlp_acc * 100):.1f}%")

# ============================================================================
# 4. RECURRENT NEURAL NETWORKS (LSTM)
# ============================================================================

class RNNDemo:
    """✓ Recurrent Neural Networks for sequences"""
    
    @staticmethod
    def lstm_basics():
        """✓ LSTM: Long Short-Term Memory"""
        print("\n" + "="*70)
        print("RECURRENT NEURAL NETWORKS (LSTM)")
        print("="*70)
        
        print("\nRNN vs LSTM:")
        print("-" * 50)
        print("RNN:\tKeeps one hidden state")
        print("     \tVanishing gradient problem in long sequences")
        print("\nLSTM:\tHas memory cells (gates)")
        print("     \tForget gate: What to discard")
        print("     \tInput gate: What to add")
        print("     \tOutput gate: What to output")
        
        print("\nWhen to use RNN/LSTM:")
        print("✓ Time series forecasting")
        print("✓ Text generation")
        print("✓ Speech recognition")
        print("✓ Machine translation")
        print("✓ Sequential data")
    
    @staticmethod
    def sequence_to_sequence():
        """✓ Simple sequence prediction with LSTM"""
        print("\n" + "="*70)
        print("LSTM FOR SEQUENCE PREDICTION")
        print("="*70)
        
        # Generate simple sequence data
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:i+seq_length])
                y.append(data[i+seq_length])
            return np.array(X), np.array(y)
        
        # Create synthetic time series
        t = np.arange(200)
        data = np.sin(t / 10) + np.random.normal(0, 0.1, 200)
        
        seq_length = 20
        X, y = create_sequences(data, seq_length)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
        
        # Reshape for LSTM [samples, timesteps, features]
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        # Build LSTM model
        model = models.Sequential([
            layers.LSTM(50, activation='relu', input_shape=(seq_length, 1)),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        print(f"Sequence length: {seq_length}")
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        print("\nModel Architecture:")
        model.summary()
        
        print("\nTraining...")
        history = model.fit(
            X_train, y_train,
            epochs=20,
            batch_size=16,
            validation_split=0.2,
            verbose=0
        )
        
        # Evaluate
        train_loss = model.evaluate(X_train, y_train, verbose=0)
        test_loss = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\nTraining Loss: {train_loss:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

# ============================================================================
# 5. TRAINING BEST PRACTICES
# ============================================================================

class TrainingBestPractices:
    """✓ Best practices for neural network training"""
    
    @staticmethod
    def demonstrate():
        """✓ Key training strategies"""
        print("\n" + "="*70)
        print("NEURAL NETWORK TRAINING BEST PRACTICES")
        print("="*70)
        
        print("\n1. Data Preprocessing:")
        print("   ✓ Normalize/standardize features")
        print("   ❌ Don't use raw features with different scales")
        
        print("\n2. Batch Size:")
        print("   ✓ Typical: 16-128")
        print("   ✓ Larger batch = stable but slow convergence")
        print("   ✓ Smaller batch = noisy but faster convergence")
        
        print("\n3. Learning Rate:")
        print("   ✓ Start with 0.001 (adam optimizer)")
        print("   ✓ If diverging: decrease learning rate")
        print("   ✓ If too slow: increase learning rate")
        
        print("\n4. Regularization (prevent overfitting):")
        print("   ✓ Dropout: Randomly disable neurons during training")
        print("   ✓ L1/L2: Penalize large weights")
        print("   ✓ Early stopping: Stop when validation loss increases")
        
        print("\n5. Activation Functions:")
        print("   ✓ ReLU: Hidden layers (best in most cases)")
        print("   ✓ Sigmoid: Binary classification output")
        print("   ✓ Softmax: Multi-class classification output")
        
        print("\n6. Optimization Algorithms:")
        print("   ✓ Adam: Adaptive moment estimation (recommended)")
        print("   ✓ SGD: Stochastic gradient descent (slower)")
        print("   ✓ RMSprop: Root mean square propagation")
        
        print("\n7. Loss Functions:")
        print("   ✓ MSE: Regression problems")
        print("   ✓ Binary Crossentropy: Binary classification")
        print("   ✓ Categorical Crossentropy: Multi-class classification")
        
        print("\n8. Monitoring Training:")
        print("   ✓ Watch training and validation metrics")
        print("   ✓ Large gap = overfitting")
        print("   ✓ Both low = underfitting")
        print("   ✓ Both high and close = good generalization")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("NEURAL NETWORKS & DEEP LEARNING")
    print("="*70)
    
    # Activation functions
    ActivationFunctions.visualize()
    
    # Simple MLP
    print("\n\n" + "SIMPLE NEURAL NETWORKS".center(70))
    simple_nn = SimpleNeuralNetwork()
    model, X_test, y_test = simple_nn.basic_mlp()
    
    # CNN
    print("\n\n" + "CONVOLUTIONAL NEURAL NETWORKS".center(70))
    cnn = CNNDemo()
    cnn.mnist_cnn()
    cnn.cnn_vs_mlp()
    
    # RNN/LSTM
    print("\n\n" + "RECURRENT NEURAL NETWORKS".center(70))
    rnn = RNNDemo()
    rnn.lstm_basics()
    rnn.sequence_to_sequence()
    
    # Best practices
    TrainingBestPractices.demonstrate()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("✓ ReLU activation for hidden layers")
    print("✓ Sigmoid/Softmax for output layers")
    print("✓ Normalize features before training")
    print("✓ Use appropriate loss functions")
    print("✓ Monitor training and validation metrics")
    print("✓ Use regularization to prevent overfitting")
    print("✓ CNN for images, RNN for sequences")
    print("="*70 + "\n")
