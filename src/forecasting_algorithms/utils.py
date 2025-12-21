# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import torch


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()

def gpu_info():
    # CUDA (NVIDIA GPUs)
    if torch.cuda.is_available():
        print("NVIDIA CUDA GPUs detected.")
        print(f"Number of CUDA GPUs: {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            print(f"\nCUDA GPU {i}:")
            print(f"  Name: {torch.cuda.get_device_name(i)}")
            print(f"  Capability: {torch.cuda.get_device_capability(i)}")
            print(f"  Memory Allocated: {torch.cuda.memory_allocated(i) / 1024 ** 2:.2f} MB")
            print(f"  Memory Reserved: {torch.cuda.memory_reserved(i) / 1024 ** 2:.2f} MB")

    # MPS (Apple GPUs - Metal backend)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("Apple Silicon GPU (MPS backend) detected.")
        # MPS doesn't expose multiple devices, so just one

    # ROCm (AMD GPUs)
    elif torch.version.hip is not None:
        print("AMD ROCm GPU detected.")
        # PyTorch on ROCm treats HIP similar to CUDA, but device queries might differ slightly

    # XPU (Intel oneAPI)
    elif hasattr(torch, 'xpu') and torch.xpu.is_available():
        print("Intel XPU (oneAPI) device detected.")
        print(f"Number of XPU devices: {torch.xpu.device_count()}")

        for i in range(torch.xpu.device_count()):
            print(f"\nXPU Device {i}:")
            print(f"  Name: {torch.xpu.get_device_name(i)}")
            # Note: Memory functions might not be implemented yet

    else:
        print("No supported GPU detected. Running on CPU.")


