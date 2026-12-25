"""ONNX Runtime sessions for Hub-hosted models."""

import contextlib
import importlib.util
import io
import os
from functools import cache
from pathlib import Path

import onnxruntime as ort
from huggingface_hub import hf_hub_download

ort.set_default_logger_severity(3)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def model_dir(repo: str) -> Path:
    """Plain per-repo folder (VPICK_MODELS, default ~/.cache/virtual-pick): ONNX Runtime requires an .onnx_data
    sidecar to sit in the model's real directory, which the Hub's symlinked blob cache does not guarantee."""
    root = Path(os.environ.get("VPICK_MODELS", Path.home() / ".cache" / "virtual-pick"))
    return root / repo.replace("/", "--")


def device() -> str:
    """VPICK_DEVICE: auto (CUDA when it loads, else CPU), cpu, or cuda (error if CUDA does not load)."""
    return os.environ.get("VPICK_DEVICE", "auto").lower()


@cache
def _preload_cuda() -> None:
    """Load CUDA/cuDNN from the PyPI nvidia-* wheels (the gpu extra), if installed; torch's copy when present."""
    if importlib.util.find_spec("torch"):
        import torch  # noqa: F401
    elif hasattr(ort, "preload_dlls"):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            ort.preload_dlls()


def providers() -> list[str]:
    if device() != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        _preload_cuda()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device() == "cuda":
        raise RuntimeError("VPICK_DEVICE=cuda but this onnxruntime build has no CUDA provider")
    return ["CPUExecutionProvider"]


@cache
def session(repo: str, filename: str, external_data: bool = False) -> ort.InferenceSession:
    """Download `filename` (and its .onnx_data sidecar) from the Hub once and open it on the best device."""
    path = hf_hub_download(repo, filename, local_dir=model_dir(repo))
    if external_data:
        hf_hub_download(repo, filename + "_data", local_dir=model_dir(repo))
    opts = ort.SessionOptions()
    opts.log_severity_level = 3 if device() == "cuda" else 4
    sess = ort.InferenceSession(path, opts, providers=providers())
    if device() == "cuda" and sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA failed to load for {filename}: install the gpu extra or check the NVIDIA driver")
    return sess
