import torch

print(torch.version.cuda)           # CUDA version PyTorch was built with
print(torch.cuda.current_device())  # Current CUDA device index
print(torch.cuda.get_device_name(0))# GPU name (0 = first GPU)
print(torch.cuda.device_count())    # How many GPUs detected

x = torch.rand(3, 3).to('cuda')
print(x)