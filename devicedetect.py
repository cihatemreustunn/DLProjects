import torch
print(torch.version.cuda)  # Should print a CUDA version like '11.8' if CUDA is enabled
print(torch.cuda.is_available())  # Should print True if GPU is detected
print(torch.cuda.device_count())  # Should print number of GPUs found