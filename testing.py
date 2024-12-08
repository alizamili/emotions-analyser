import torch
import torch.nn as nn

# Check CUDA availability
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU detected")

# Force CUDA usage
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Dummy model and input
model = nn.Linear(10, 1).to(device)
print("Model device:", next(model.parameters()).device)

x = torch.randn(1, 10).to(device)
output = model(x)
print("Output device:", output.device)
