"""Benchmark runner — shared by the POST /benchmark endpoint and the
``scripts/benchmark.py`` CLI, so both report the same numbers.

A ``generate_fn`` is any callable ``fn(prompt) -> dict`` returning at
least ``generated_text`` and ``latency_ms`` (the shape
``app.main._generate_text`` returns). The runner only measures; it
never downloads a model and never invents numbers — every figure in
the output comes from a real call, or is ``null`` when it does not
apply (e.g. peak VRAM on CPU).
"""

from __future__ import annotations

import statistics

from . import gpu

DEFAULT_PROMPTS = [
    "Explain what a GPU does in one sentence.",
    "Write a one-line Python function that adds two numbers.",
    "List three reasons DevOps teams monitor GPU utilisation.",
]


def _tokens_per_sec(result: dict) -> float | None:
    # Respect an explicit value first — a mock generator sets
    # tokens_per_sec to None on purpose (a mock has no inference
    # speed, and computing one from its overhead would invent a
    # number). Otherwise derive it from latency + tokens.
    if "tokens_per_sec" in result:
        return result["tokens_per_sec"]
    latency_ms = result.get("latency_ms")
    tokens = result.get("tokens")
    if not latency_ms or not tokens:
        return None
    return round(tokens / (latency_ms / 1000.0), 1)


def run_benchmark(generate_fn, prompts=None, max_new_tokens: int = 64) -> dict:
    """Run ``generate_fn`` over each prompt and summarise the results.

    ``generate_fn`` is called as ``generate_fn(prompt,
    max_new_tokens=max_new_tokens)`` when it accepts that keyword, and
    as ``generate_fn(prompt)`` otherwise (so test doubles with a
    one-argument signature keep working).
    """
    prompts = list(prompts) if prompts else list(DEFAULT_PROMPTS)
    gpu.reset_peak_vram()

    results = []
    for prompt in prompts:
        try:
            result = generate_fn(prompt, max_new_tokens=max_new_tokens)
        except TypeError:
            result = generate_fn(prompt)
        entry = {
            "prompt": prompt,
            "generated_text": result.get("generated_text", ""),
            "tokens": result.get("tokens"),
            "latency_ms": result.get("latency_ms"),
            "tokens_per_sec": _tokens_per_sec(result),
            "device": result.get("device", gpu.get_device()),
            "model": result.get("model"),
            "mock": bool(result.get("mock", False)),
        }
        results.append(entry)

    # `is not None`, not truthiness: a 0.0 ms mock latency is a real
    # (if meaningless) measurement and must not be dropped.
    latencies = [r["latency_ms"] for r in results if r["latency_ms"] is not None]
    rates = [r["tokens_per_sec"] for r in results if r["tokens_per_sec"] is not None]
    total_tokens = sum(r["tokens"] for r in results if r["tokens"])

    return {
        "results": results,
        "summary": {
            "prompts_run": len(results),
            "model": results[0]["model"] if results else None,
            "device": results[0]["device"] if results else gpu.get_device(),
            "mock": any(r["mock"] for r in results),
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
            "mean_tokens_per_sec": round(statistics.mean(rates), 1) if rates else None,
            "total_tokens": total_tokens,
            "peak_vram_mb": gpu.get_peak_vram_mb(),
            # peak_vram_mb is null on CPU: there is no GPU memory to
            # measure. It is a real torch.cuda figure on a GPU run.
        },
    }
