"""API tests — fast, no GPU, no model download.

/generate and /benchmark are tested with a fake generator
monkeypatched over ``app.main._generate_text``, so these tests
prove the HTTP + benchmark-reporting logic, not the model. The real
model path is exercised on Colab / a GPU machine, never in CI.
"""

import app.main as main_module
from app import gpu
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def _fake_generate(prompt, max_new_tokens=64):
    return {
        "generated_text": "Fake answer about GPUs.",
        "tokens": 4,
        "latency_ms": 20.0,
        "tokens_per_sec": 200.0,
        "device": "cpu",
        "model": "test-model",
        "mock": True,
    }


def test_health_reports_model_and_device():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"]  # model name is always reported
    assert body["device"] in ("cpu", "cuda")
    assert "cuda_available" in body
    assert len(body["default_prompts"]) == 3


def test_generate_uses_fake_generator(monkeypatch):
    monkeypatch.setattr(main_module, "_generate_text", _fake_generate)
    resp = client.post("/generate", json={"prompt": "What is a GPU?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["generated_text"] == "Fake answer about GPUs."
    assert body["tokens"] == 4
    assert body["latency_ms"] == 20.0
    assert body["tokens_per_sec"] == 200.0
    assert body["device"] == "cpu"
    assert body["model"] == "test-model"
    assert body["mock"] is True


def test_generate_rejects_empty_prompt():
    resp = client.post("/generate", json={"prompt": ""})
    assert resp.status_code == 422


def test_benchmark_returns_summary(monkeypatch):
    monkeypatch.setattr(main_module, "_generate_text", _fake_generate)
    resp = client.post("/benchmark", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 3  # the fixed default prompt set
    assert body["summary"]["prompts_run"] == 3
    assert body["summary"]["mean_latency_ms"] == 20.0
    assert body["summary"]["mean_tokens_per_sec"] == 200.0
    assert body["summary"]["total_tokens"] == 12
    assert body["summary"]["mock"] is True
    # Peak VRAM is null on CPU — there is no GPU memory to measure.
    assert body["summary"]["peak_vram_mb"] is None


def test_benchmark_accepts_custom_prompts(monkeypatch):
    monkeypatch.setattr(main_module, "_generate_text", _fake_generate)
    resp = client.post(
        "/benchmark", json={"prompts": ["One?", "Two?"]}
    )
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 2


def test_gpu_helpers_are_safe_without_a_gpu():
    # This VM has no GPU and no nvidia-smi: both must degrade cleanly.
    assert gpu.get_device() in ("cpu", "cuda")
    assert gpu.get_gpu_info() is None
    assert gpu.get_cuda_memory_stats() == {}
    assert gpu.get_peak_vram_mb() is None
