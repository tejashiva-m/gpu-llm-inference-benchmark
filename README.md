# gpu-llm-inference-benchmark

Run a small LLM on a GPU, measure it honestly, and compare it with CPU.

A FastAPI service that loads **Qwen2.5-1.5B-Instruct** (~3 GB in fp16 — small enough for a free Google Colab T4 GPU), generates text, and reports the numbers that actually matter for inference: **latency, tokens/sec, and peak VRAM**. Same prompts, same code, on GPU and on CPU, so the comparison is fair.

Built on the pattern from [genai-rag-fastapi](https://github.com/tejashiva-m/genai-rag-fastapi): FastAPI + Docker + GitHub Actions CI.

## What you learn

| Concept | What it means here |
|---|---|
| **CUDA cores** | The GPU's parallel workers. A 1.5B model does billions of multiply-adds per token — a CPU does them one batch at a time, a GPU does thousands at once. |
| **VRAM** | GPU memory. It holds the model weights (~3 GB for this model in fp16) plus the KV cache for the tokens being generated. If the model doesn't fit, it doesn't run. Check it with `nvidia-smi` or `GET /health`. |
| **Tokens/sec** | Inference throughput: how many output tokens per second. The headline speed number. |
| **TTFT (time to first token)** | How long until the first token appears — what a user actually feels. Latency per prompt in the benchmark is the closest measure here. |
| **Quantization (4-bit)** | Shrinking weights so a bigger model fits in less VRAM, at some quality cost. Documented in `app/gpu.py` (`QUANTIZATION_NOTES`); **not enabled by default** — this model fits on a T4 without it. |
| **Batching** | Generating for several prompts at once raises total tokens/sec. Not implemented yet — listed under "Try next". |

## Honest limits — read this first

- **No benchmark numbers are included in this repo.** The sample in `results/sample_benchmark.json` is all `null`s on purpose. Every number you see must come from a run you actually did.
- **No GPU was available where this was built**, so GPU results are to-be-run on Colab (below). Nothing here claims a tokens/sec, VRAM figure, or GPU model that wasn't measured.
- **CPU inference is real but slow.** A 1.5B model on CPU does a few tokens per second. The service still works — it just takes seconds per prompt. That slowness is the point of the comparison.
- **Small model only.** 1.5B Instruct is a learning model, not a production one. This is not production inference, not vLLM, and not Bedrock/MCP — those are not claimed anywhere here.
- **First run downloads ~3 GB** of model weights (Hugging Face). After that they're cached.

## Endpoints

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, model name, device (`cuda`/`cpu`), GPU info from `nvidia-smi` (null on CPU), default prompts. |
| `POST /generate` | `{"prompt": "...", "max_new_tokens": 64}` → generated text + `latency_ms`, `tokens`, `tokens_per_sec`, `device`, `model`, `mock`. |
| `POST /benchmark` | `{"prompts": [...]}` (or `{}` for the 3 fixed prompts) → per-prompt results + summary (mean latency, mean tokens/sec, peak VRAM — null on CPU). |

`mock: true` in a response means the model could not be loaded on that machine and the text is a labelled fallback, not real inference. A real run has `mock: false`.

## Run on CPU locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch is the slow, ~2 GB part
uvicorn app.main:app --port 8000

curl localhost:8000/health
curl -X POST localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain what a GPU does in one sentence."}'
curl -X POST localhost:8000/benchmark -H 'Content-Type: application/json' -d '{}'
```

Or just the benchmark, no server:

```bash
python scripts/benchmark.py            # real model, CPU here
python scripts/benchmark.py --mock     # labelled mock, no download
```

Results go to `results/benchmark.json` (gitignored — your numbers, not committed).

## Run on a free Colab T4 GPU — step by step

1. Open `notebooks/colab_gpu_benchmark.ipynb` in Google Colab (File → Upload notebook).
2. Runtime → Change runtime type → **T4 GPU** → Save.
3. Run the cells top to bottom. The notebook checks the GPU with `nvidia-smi`, installs `transformers`, clones this repo, and runs the benchmark.
4. First run downloads the ~3 GB model — give it a few minutes.
5. Optional CPU comparison: run `!FORCE_CPU=1 python scripts/benchmark.py --output results/benchmark_cpu.json` (slow — several minutes), then run the comparison cell. It prints a GPU vs CPU table only if both runs exist.

## Run with Docker + NVIDIA Container Toolkit

```bash
# CPU only (no GPU needed):
docker compose up --build

# With a GPU: first uncomment the deploy.resources block in
# docker-compose.yml, then:
docker compose up --build
# or: docker run --gpus all -p 8000:8000 gpu-llm-inference-benchmark
```

Needs an NVIDIA GPU + the NVIDIA Container Toolkit on the host. Without them the container still runs — on CPU.

## Configuration

| Env var | Default | Notes |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Any Hugging Face text-generation model. Try `Qwen/Qwen2.5-0.5B-Instruct` for a faster CPU run, or `Qwen/Qwen2.5-3B-Instruct` on a T4 and watch VRAM. |
| `FORCE_CPU` | unset | `FORCE_CPU=1` forces CPU even when a GPU is present — for a fair comparison on the same machine. |

## Project layout

```
app/main.py          FastAPI: /health, /generate, /benchmark; lazy model load
app/gpu.py           Device detection, nvidia-smi parsing, CUDA memory, quantization notes
app/benchmark.py     Benchmark runner (shared by the API and the CLI)
scripts/benchmark.py CLI: run the benchmark, write results/benchmark.json
notebooks/colab_gpu_benchmark.ipynb   Colab notebook (GPU check → benchmark → CPU vs GPU table)
tests/test_api.py     Tests with a fake generator — no GPU, no model download
results/sample_benchmark.json         Labelled sample; real results are gitignored
```

## Tests

```bash
pip install fastapi httpx pytest   # light deps only — no torch, no model
pytest tests/ -v
```

Tests use a fake generator, so they pass on a CPU-only machine with no model download. The real model path is exercised on Colab / a GPU machine, never in CI.

## Try next

- **Quantization:** enable 4-bit (see `app/gpu.py`) and re-run — less VRAM, how different is the output?
- **Bigger model:** `MODEL_NAME=Qwen/Qwen2.5-3B-Instruct` on a T4 — does it still fit in 16 GB VRAM?
- **Batching:** generate for 4 prompts at once and compare total tokens/sec with one-by-one.
- **Monitoring:** scrape GPU utilisation into Prometheus (nvidia-smi / DCGM exporter) and alert on it, the way you'd monitor CPU.
