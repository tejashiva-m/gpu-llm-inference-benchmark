"""CLI benchmark runner: ``python scripts/benchmark.py``.

Runs the same prompts as POST /benchmark, through the same
``app.benchmark.run_benchmark`` code, and writes the result to
``results/benchmark.json`` (gitignored — your numbers are yours;
only ``results/sample_benchmark.json`` is committed, with nulls).

By default it tries the real model path (CUDA if available, CPU
otherwise). Use ``--mock`` to skip the model entirely and exercise
the reporting path with the clearly-labelled mock generator.

Examples:
    python scripts/benchmark.py
    python scripts/benchmark.py --mock --output results/my_run.json
    MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct python scripts/benchmark.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import gpu  # noqa: E402
from app.benchmark import DEFAULT_PROMPTS, run_benchmark  # noqa: E402
from app.main import MODEL_NAME, _generate_text, _mock_generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark LLM inference on GPU/CPU")
    parser.add_argument("--output", default="results/benchmark.json",
                        help="Where to write the JSON result")
    parser.add_argument("--mock", action="store_true",
                        help="Use the labelled mock generator (no model download)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    generate_fn = _mock_generate if args.mock else _generate_text
    result = run_benchmark(generate_fn, max_new_tokens=args.max_new_tokens)

    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "device": gpu.get_device(),
        "gpu": gpu.get_gpu_info(),
        "prompts": DEFAULT_PROMPTS,
        **result,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    s = result["summary"]
    print(f"model:          {MODEL_NAME}")
    print(f"device:         {s['device']}  (mock: {s['mock']})")
    print(f"prompts run:    {s['prompts_run']}")
    print(f"mean latency:   {s['mean_latency_ms']} ms")
    print(f"mean speed:     {s['mean_tokens_per_sec']} tokens/sec")
    print(f"peak VRAM:      {s['peak_vram_mb']} MB  (null on CPU — no GPU memory)")
    print(f"wrote:          {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
