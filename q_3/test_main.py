import torch
import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv('binary_data.csv')
X = torch.tensor(data[['feature1', 'feature2']].values, dtype=torch.float32)
y = torch.tensor(data['label'].values, dtype=torch.float32).view(-1, 1)

# Initialize parameters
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
    Z1 = X @ W1 + b1
    A1 = torch.relu(Z1)
    Z2 = A1 @ W2 + b2
    Y_pred = torch.sigmoid(Z2)

    # Compute binary cross-entropy loss
    loss = torch.nn.functional.binary_cross_entropy(Y_pred, y)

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

    # Print loss and accuracy every 10 epochs
    if (epoch + 1) % 10 == 0:
        accuracy = ((Y_pred > 0.5).float() == y).float().mean().item() * 100
        print(f'Epoch {epoch + 1}: Loss = {loss.item():.2f}, Accuracy: {accuracy:.2f}%')