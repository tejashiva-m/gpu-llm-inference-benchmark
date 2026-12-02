"""FastAPI GPU LLM inference + benchmark service.

Endpoints:
    GET  /health     — liveness, model name, device (cuda/cpu), GPU info.
    POST /generate   — run the model on one prompt, return the text plus
                       latency, tokens, tokens/sec, device and model.
    POST /benchmark  — run the fixed prompt set, return per-prompt and
                       summary stats (see app/benchmark.py).

Model loading is LAZY: importing this module never downloads anything
and never needs a GPU. The model (default Qwen/Qwen2.5-1.5B-Instruct,
~3 GB in fp16 — small enough for a free Colab T4) is loaded on the
first /generate or /benchmark call, on CUDA when available and on CPU
otherwise. CPU inference of a 1.5B model is real but slow — expect
seconds per token, not a broken service.

If the model cannot be loaded at all (no network, no transformers,
no torch — e.g. a minimal CI container), the service still answers
with a CLEARLY LABELLED mock response (``"mock": true`` and a note in
the text) instead of failing or pretending. The mock is a fallback
of last resort, not the normal path.
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import gpu
from .benchmark import DEFAULT_PROMPTS, run_benchmark

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW_TOKENS_LIMIT = 256

app = FastAPI(title="gpu-llm-inference-benchmark")

_pipeline = None
_pipeline_error: str | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Prompt to generate from")
    max_new_tokens: int = Field(64, ge=1, le=MAX_NEW_TOKENS_LIMIT)


class BenchmarkRequest(BaseModel):
    prompts: list[str] | None = Field(
        None, description="Prompts to run; defaults to the 3 fixed prompts"
    )
    max_new_tokens: int = Field(64, ge=1, le=MAX_NEW_TOKENS_LIMIT)


def _load_pipeline():
    """Load the transformers text-generation pipeline once, or None.

    Returns (pipeline, error). A failed load is cached so a request
    does not retry a multi-GB download on every call.
    """
    global _pipeline, _pipeline_error
    if _pipeline is not None or _pipeline_error is not None:
        return _pipeline, _pipeline_error
    try:
        from transformers import pipeline  # imported lazily: optional dep

        device = 0 if gpu.is_cuda_available() else -1
        _pipeline = pipeline(
            "text-generation",
            model=MODEL_NAME,
            device=device,
            torch_dtype="auto",
        )
    except Exception as exc:  # noqa: BLE001 - any load failure -> mock
        _pipeline_error = f"{type(exc).__name__}: {exc}"
        _pipeline = None
    return _pipeline, _pipeline_error


def _mock_generate(prompt: str, max_new_tokens: int) -> dict:
    """Clearly-labelled fallback used ONLY when the model cannot load.

    Reports its own (tiny) latency, but tokens_per_sec is explicitly
    None: a mock performs no inference, so any speed figure would be
    invented. ``app.benchmark`` respects that explicit None.
    """
    started = time.perf_counter()
    text = (
        "[MOCK GENERATOR — the model could not be loaded on this machine, "
        f"so no real inference ran. Reason: {_pipeline_error or 'model not loaded'}. "
        "Run on a machine with network + torch/transformers, or on Colab, "
        "for a real GPU/CPU result.] "
        f"Echo of your prompt (first 200 chars): {prompt[:200]}"
    )
    return {
        "generated_text": text,
        "tokens": len(text.split()),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "tokens_per_sec": None,
        "device": gpu.get_device(),
        "model": MODEL_NAME,
        "mock": True,
    }


def _count_tokens(text: str, pipeline_obj=None) -> int:
    """Token count: exact via the tokenizer when available, otherwise
    a word-count approximation (labelled as such by the caller)."""
    if pipeline_obj is not None:
        try:
            return len(pipeline_obj.tokenizer.encode(text))
        except Exception:
            pass
    return len(text.split())


def _generate_text(prompt: str, max_new_tokens: int = 64) -> dict:
    """Generate once. Returns generated_text, tokens, latency_ms,
    tokens_per_sec, device, model, mock. Never raises for a load
    failure — that path returns the labelled mock instead."""
    started = time.perf_counter()
    pipe, _error = _load_pipeline()
    if pipe is None:
        result = _mock_generate(prompt, max_new_tokens)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["tokens_per_sec"] = None  # a mock has no inference speed
        return result

    outputs = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # deterministic: same prompt -> same output
        return_full_text=False,
    )
    text = outputs[0]["generated_text"]
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    tokens = _count_tokens(text, pipe)
    return {
        "generated_text": text,
        "tokens": tokens,
        "latency_ms": latency_ms,
        "tokens_per_sec": round(tokens / (latency_ms / 1000.0), 1) if latency_ms else None,
        "device": gpu.get_device(),
        "model": MODEL_NAME,
        "mock": False,
    }


@app.get("/health")
def health():
    info = gpu.describe_device()
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": info["device"],
        "cuda_available": info["cuda_available"],
        "torch_installed": info["torch_installed"],
        "gpu": info["gpu"],
        "default_prompts": DEFAULT_PROMPTS,
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    result = _generate_text(req.prompt, max_new_tokens=req.max_new_tokens)
    return {
        "prompt": req.prompt,
        "generated_text": result["generated_text"],
        "tokens": result["tokens"],
        "latency_ms": result["latency_ms"],
        "tokens_per_sec": result["tokens_per_sec"],
        "device": result["device"],
        "model": result["model"],
        "mock": result["mock"],
    }


@app.post("/benchmark")
def benchmark(req: BenchmarkRequest):
    return run_benchmark(
        _generate_text,
        prompts=req.prompts,
        max_new_tokens=req.max_new_tokens,
    )
