import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Function to generate or load dataset
def load_data(file_path=None):
    if file_path:
        df = pd.read_csv(file_path)
    else:
        X, y = make_classification(n_samples=100, n_features=2, n_classes=2, random_state=1)
        df = pd.DataFrame(X, columns=['f1', 'f2'])
        df['label'] = y
        df.to_csv('binary_data.csv', index=False)
    return df

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Derivative of the sigmoid function
def sigmoid_derivative(z):
    return z * (1 - z)

# Binary cross-entropy loss function
def binary_cross_entropy(y_true, y_pred):
    return -np.mean(y_true * np.log(y_pred + 1e-15) + (1 - y_true) * np.log(1 - y_pred + 1e-15))

# Single-layer ANN class
class SingleLayerANN:
    def __init__(self, input_size, learning_rate=0.01):
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand(1)
        self.learning_rate = learning_rate

    def forward(self, X):
        z = np.dot(X, self.weights) + self.bias
        return sigmoid(z)

    def backward(self, X, y, y_pred):
        error = y_pred - y
        d_weights = np.dot(X.T, error * sigmoid_derivative(y_pred))
        d_bias = np.sum(error * sigmoid_derivative(y_pred))
        self.weights -= self.learning_rate * d_weights
        self.bias -= self.learning_rate * d_bias

    def train(self, X, y, epochs):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = binary_cross_entropy(y, y_pred)
            self.backward(X, y, y_pred)
            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f'Epoch {epoch + 1}: Loss = {loss:.2f}')

    def predict(self, X):
        y_pred = self.forward(X)
        return np.round(y_pred)

# Main function to execute the training and testing
def main():
    # Load dataset
    df = load_data('binary_data.csv')
    X = df[['f1', 'f2']].values
    y = df['label'].values

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train the model
    model = SingleLayerANN(input_size=X_train.shape[1], learning_rate=0.01)
    model.train(X_train, y_train, epochs=100)

    # Test the model
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test) * 100
    print(f'Accuracy on test set = {accuracy:.2f}%')

if __name__ == '__main__':
    main()