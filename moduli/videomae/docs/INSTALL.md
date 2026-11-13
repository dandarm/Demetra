# VideoMAEv2 Installation

The canonical dependency file is the repository-root `requirements.txt`. Run
the following commands from the repository root after choosing a PyTorch
variant documented in the root README.

```
python -m pip install -r requirements-cuda118.txt  # NVIDIA CUDA 11.8
# or: python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.txt
```

### Note:
- **The above commands are for reference only**, please configure your own environment according to your needs.
- We recommend installing **`PyTorch >= 1.12.0`**, which may greatly reduce the GPU memory usage.
- It is recommended to install **`timm == 0.4.12`**, because some of the APIs we use are deprecated in the latest version of timm.
- We have supported pre-training with `PyTorch 2.0`, but it has not been fully tested.
