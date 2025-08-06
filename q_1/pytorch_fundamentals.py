import torch

# Check if GPU is available and set device accordingly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Step 1: Create two tensors A and B
A = torch.randn(3, 2, device=device)  # Tensor A of shape (3, 2)
B = torch.randn(2, 3, device=device)  # Tensor B of shape (2, 3)

# Step 2: Compute matrix multiplication C = A @ B
C = A @ B

# Step 3: Compute element-wise addition D = A + torch.ones_like(A)
D = A + torch.ones_like(A)

# Print the results
print("A:", A)
print("B:", B)
print("C:", C)
print("D:", D)

# Check if C is on GPU
print("C is on device:", C.device)