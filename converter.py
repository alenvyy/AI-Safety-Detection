from safetensors.torch import load_file
import torch

# Load the safe tensor weights
weights = load_file("yolo-safety.safetensors")

# Save as .pt for Ultralytics
torch.save(weights, "yolo-safety.pt")