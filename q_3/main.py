import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv('binary_data.csv')
X = data.iloc[:, :-1].values  # Features
y = data.iloc[:, -1].values    # Target

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

# Initialize weights and biases
W1 = torch.randn(2, 4, requires_grad=True)
b1 = torch.zeros(1, 4, requires_grad=True)
W2 = torch.randn(4, 1, requires_grad=True)
b2 = torch.zeros(1, 1, requires_grad=True)

# Hyperparameters
lr = 0.01
epochs = 100

# Training loop
for epoch in range(epochs):
    # Forward pass
    Z1 = X_train_tensor @ W1 + b1
    A1 = torch.relu(Z1)
    Z2 = A1 @ W2 + b2
    Y_pred = torch.sigmoid(Z2)

    # Compute Binary Cross-Entropy Loss
    loss = torch.nn.functional.binary_cross_entropy(Y_pred, y_train_tensor)

    # Backward pass
    loss.backward()

    # Update weights
    with torch.no_grad():
        W1 -= lr * W1.grad
        b1 -= lr * b1.grad
        W2 -= lr * W2.grad
        b2 -= lr * b2.grad

        # Zero gradients
        W1.grad.zero_()
        b1.grad.zero_()
        W2.grad.zero_()
        b2.grad.zero_()

    # Print loss every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch + 1}: Loss = {loss.item():.2f}')

# Evaluate accuracy on the training set
with torch.no_grad():
    Y_train_pred = (Y_pred > 0.5).float()
    accuracy = (Y_train_pred.eq(y_train_tensor).sum() / y_train_tensor.size(0)) * 100
    print(f'Accuracy: {accuracy.item():.1f}%')