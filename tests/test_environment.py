# tests/test_environment.py
from pathlib import Path
import requests
import torch
import yaml
from pydantic import BaseModel


class PingSchema(BaseModel):
    status: str
    gpu_ready: bool


def run_smoke_test() -> None:
    print("=== 1. Checking Project Folders & Config ===")
    required_dirs = [
        "configs",
        "data/raw",
        "data/processed",
        "data/cache",
        "artifacts/indexes",
        "artifacts/results",
        "src/data",
        "src/retrieval",
        "src/llm",
        "src/causal",
        "src/evaluation",
        "notebooks",
        "tests",
    ]
    for d in required_dirs:
        assert Path(d).is_dir(), f"Missing directory: {d}"

    with open("configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"Config loaded for project: {cfg['project']['name']}")

    print("\n=== 2. Checking RTX 2080 Super CUDA Availability ===")
    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU ONLY"
    print(f"PyTorch CUDA available: {cuda_ok} | Device: {device_name}")
    assert cuda_ok, "PyTorch did not detect your RTX 2080 Super GPU!"

    base_url = cfg["llm_router"]["ollama_base_url"]

    print("\n=== 3. Checking Ollama Embedding Model (nomic-embed-text) ===")
    emb_resp = requests.post(
        f"{base_url}/api/embed",
        json={
            "model": cfg["retrieval"]["embedding_model"],
            "input": ["waterproof breathable rain jacket for monsoon commute"],
        },
        timeout=30,
    )
    emb_resp.raise_for_status()
    vec = emb_resp.json()["embeddings"][0]
    print(f"Embedding received! Vector dimension: {len(vec)} (expected 768)")
    assert len(vec) == 768

    print("\n=== 4. Checking Ollama Structured JSON LLM (qwen3:4b) ===")
    llm_resp = requests.post(
        f"{base_url}/api/generate",
        json={
            "model": cfg["llm_router"]["model_name"],
            "prompt": "Return status='ok' and gpu_ready=true.",
            "stream": False,
            "think": cfg["llm_router"].get("think", False),
            "format": PingSchema.model_json_schema(),
            "options": {"temperature": 0.0, "num_predict": 80},
        },
        timeout=30,
    )
    llm_resp.raise_for_status()
    parsed = PingSchema.model_validate_json(llm_resp.json()["response"])
    latency_ms = llm_resp.json().get("total_duration", 0) / 1e6
    print(
        f"Structured JSON parsed: {parsed.model_dump()} | Latency: {latency_ms:.1f} ms"
    )

    print("\nALL STAGE 1 CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_smoke_test()
