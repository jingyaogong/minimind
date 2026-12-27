"""
设备兼容工具：统一适配 CUDA / 昇腾 Ascend NPU / CPU。
在昇腾环境下导入 torch_npu 后即可自动选择 npu 设备，未安装 torch_npu 时保持原有 CUDA/CPU 行为。
"""
import os
from contextlib import nullcontext

import torch

try:  # 昇腾环境
    import torch_npu  # noqa: F401
except ImportError:  # 非昇腾环境
    torch_npu = None


def is_npu_available():
    return hasattr(torch, "npu") and torch.npu.is_available()


def is_cuda_available():
    return torch.cuda.is_available()


def is_accelerator_available():
    return is_npu_available() or is_cuda_available()


def get_default_device():
    if is_npu_available():
        return "npu:0"
    if is_cuda_available():
        return "cuda:0"
    return "cpu"


def get_device_type(device=None):
    if device is None:
        return torch.device(get_default_device()).type
    return torch.device(device).type


def is_accelerator_device(device=None):
    return get_device_type(device) in ("cuda", "npu")


def get_device_module(device=None):
    device_type = get_device_type(device)
    if device_type == "npu":
        return torch.npu
    if device_type == "cuda":
        return torch.cuda
    return None


def device_with_rank(device, local_rank):
    """DDP 下为设备追加 local_rank 编号，例如 cuda:0 / npu:0。"""
    device_type = get_device_type(device)
    if device_type not in ("cuda", "npu"):
        return device
    return f"{device_type}:{local_rank}"


def get_distributed_backend(device=None):
    device_type = get_device_type(device)
    if device_type == "npu":
        return "hccl"
    if device_type == "cuda":
        return "nccl"
    return "gloo"


def set_device(local_rank, device=None):
    module = get_device_module(device if device is not None else get_default_device())
    if module is not None:
        module.set_device(local_rank)


def seed_device(seed):
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def empty_cache(device=None):
    module = get_device_module(device if device is not None else get_default_device())
    if module is not None:
        module.empty_cache()


def synchronize(device=None):
    module = get_device_module(device if device is not None else get_default_device())
    if module is not None:
        module.synchronize()


def supports_bfloat16(device=None):
    device_type = get_device_type(device)
    if device_type == "npu":
        return not hasattr(torch.npu, "is_bf16_supported") or torch.npu.is_bf16_supported()
    if device_type == "cuda":
        return torch.cuda.is_bf16_supported(including_emulation=False)
    return False


def get_device_name(device=None):
    device_type = get_device_type(device)
    if device_type == "npu":
        return torch.npu.get_device_name(device)
    if device_type == "cuda":
        return torch.cuda.get_device_name(device)
    return "CPU"


def get_autocast_context(device, dtype, enabled=True):
    device_type = get_device_type(device)
    if not enabled or device_type not in ("cuda", "npu"):
        return nullcontext()
    if device_type == "npu":
        return torch.npu.amp.autocast(enabled=enabled, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=dtype)


def get_grad_scaler(device, enabled=True):
    device_type = get_device_type(device)
    if device_type == "npu":
        return torch.npu.amp.GradScaler(enabled=enabled)
    if device_type == "cuda":
        return torch.cuda.amp.GradScaler(enabled=enabled)
    return torch.amp.GradScaler("cpu", enabled=False)


def get_dist_backend_from_env(default_backend):
    return os.environ.get("DIST_BACKEND", default_backend)
