"""GPU detection and reporting helpers.

Everything here is defensive: this code must work on a machine with no
GPU, no ``nvidia-smi`` and no ``torch`` installed at all (that is the
normal case on a laptop / in CI). A missing GPU is reported as
``device == "cpu"`` and ``gpu_info is None`` — never as an exception.

Concepts the project teaches (see README):
- CUDA cores do the parallel maths; VRAM holds the model weights +
  the KV cache for the tokens being generated.
- ``tokens/sec`` and time-to-first-token (TTFT) are the two numbers
  that matter for inference speed; VRAM is the number that decides
  whether a model fits at all.
- Quantization (4-bit) shrinks the weights so a bigger model fits in
  less VRAM, at some quality cost — it is optional here.
"""

from __future__ import annotations

import os
import shutil
import subprocess

try:
    import torch
except ImportError:  # torch is optional for the API/tests; see README
    torch = None  # type: ignore[assignment]

# 4-bit quantization is OPTIONAL. It needs bitsandbytes + a CUDA GPU,
# and it is only worth it when a model does not fit in VRAM at full
# precision. Do not enable it by default: it changes output quality
# and adds a dependency that fails on CPU-only machines.
QUANTIZATION_NOTES = {
    "method": "4-bit quantization via bitsandbytes (BitsAndBytesConfig, "
    "load_in_4bit=True)",
    "when_to_use": "When the model weights in full (fp16/bf16) precision "
    "do not fit in the GPU's VRAM.",
    "effect": "Roughly 4x smaller weights than fp32, ~2x smaller than "
    "fp16 — so a ~3 GB fp16 model fits in ~1.5 GB. Quality drops a "
    "little; always benchmark the quantized model against the full one.",
    "requirements": "CUDA GPU, bitsandbytes installed, transformers "
    "BitsAndBytesConfig. Not available on CPU-only machines.",
    "status_in_this_project": "Documented only — not enabled. "
    "Qwen2.5-1.5B-Instruct in fp16 is ~3 GB and fits on a free Colab "
    "T4 (16 GB VRAM) without quantization.",
}


def get_device() -> str:
    """Return ``"cuda"`` if a CUDA GPU is usable, else ``"cpu"``.

    ``FORCE_CPU=1`` overrides detection — useful for a fair CPU-vs-GPU
    comparison on the same Colab machine.
    """
    if os.environ.get("FORCE_CPU") == "1":
        return "cpu"
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def is_cuda_available() -> bool:
    return get_device() == "cuda"


def get_gpu_info() -> dict | None:
    """Parse ``nvidia-smi`` once. Returns None when there is no GPU.

    Safe to call anywhere: missing binary, timeout, or a parse failure
    all return None instead of raising.
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,"
                "utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    parts = [p.strip() for p in out.stdout.strip().split(",")]
    if len(parts) != 5:
        return None
    try:
        return {
            "name": parts[0],
            "memory_total_mb": int(float(parts[1])),
            "memory_used_mb": int(float(parts[2])),
            "utilization_gpu_percent": int(float(parts[3])),
            "temperature_c": int(float(parts[4])),
        }
    except ValueError:
        return None


def get_cuda_memory_stats() -> dict:
    """torch.cuda memory counters, or {} when CUDA is unavailable."""
    if torch is None or not is_cuda_available():
        return {}
    try:
        stats = torch.cuda.memory_stats()
        return {
            "allocated_mb": round(stats.get("allocated_bytes.all.current", 0) / 1024**2, 1),
            "reserved_mb": round(stats.get("reserved_bytes.all.current", 0) / 1024**2, 1),
            "peak_allocated_mb": round(stats.get("allocated_bytes.all.peak", 0) / 1024**2, 1),
        }
    except Exception:
        return {}


def reset_peak_vram() -> None:
    """Reset torch's peak-VRAM counter before a benchmark run."""
    if torch is not None and is_cuda_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def get_peak_vram_mb() -> float | None:
    """Peak VRAM allocated (MB) since the last reset, or None on CPU."""
    if torch is None or not is_cuda_available():
        return None
    try:
        return round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    except Exception:
        return None


def describe_device() -> dict:
    """One summary dict for /health: device, GPU (if any), torch state."""
    return {
        "device": get_device(),
        "cuda_available": is_cuda_available(),
        "torch_installed": torch is not None,
        "gpu": get_gpu_info(),
        "cuda_memory": get_cuda_memory_stats(),
    }
