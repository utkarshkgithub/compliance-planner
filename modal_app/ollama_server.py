"""Ollama on a Modal T4, exposed as an OpenAI-compatible API at <url>/v1.

One-time:   uv run modal run modal_app/ollama_server.py::pull_models
Deploy:     uv run modal deploy modal_app/ollama_server.py

The endpoint uses Modal proxy auth: callers must send `Modal-Key` / `Modal-Secret`
headers (create a proxy auth token in the Modal dashboard).
"""

import subprocess
import time
import urllib.request

import modal

OLLAMA_PORT = 11434
MODELS_DIR = "/models"
MODELS = ["qwen3:8b"]  # Q4_K_M, ~5.2 GB: fits a 16 GB T4 with room for KV cache

image = (
    modal.Image.from_registry("ollama/ollama:latest", add_python="3.12")
    .entrypoint([])
    .env(
        {
            "OLLAMA_HOST": f"0.0.0.0:{OLLAMA_PORT}",
            "OLLAMA_MODELS": MODELS_DIR,
            # Retrieved context + instructions is ~8-12k tokens; the default window is too small.
            "OLLAMA_CONTEXT_LENGTH": "16384",
            # KV cache for qwen3-8b is ~2.4 GB per 16k-token slot; 2 slots + weights stay under 16 GB.
            "OLLAMA_NUM_PARALLEL": "2",
            "OLLAMA_KEEP_ALIVE": "-1",
        }
    )
)
volume = modal.Volume.from_name("compliance-planner-ollama", create_if_missing=True)
app = modal.App("compliance-planner-llm", image=image)


def _start_ollama() -> subprocess.Popen:
    proc = subprocess.Popen(["ollama", "serve"])
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{OLLAMA_PORT}/api/version", timeout=1)
            return proc
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("ollama serve did not become ready")


@app.function(volumes={MODELS_DIR: volume}, timeout=1800)
def pull_models() -> None:
    """Download model weights into the shared volume (no GPU needed)."""
    _start_ollama()
    for name in MODELS:
        subprocess.run(["ollama", "pull", name], check=True)
    volume.commit()
    subprocess.run(["ollama", "list"], check=True)


@app.function(
    gpu="T4",
    cpu=2.0,
    memory=16384,
    volumes={MODELS_DIR: volume},
    scaledown_window=300,
    timeout=3600,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=OLLAMA_PORT, startup_timeout=300, requires_proxy_auth=True)
def serve() -> None:
    _start_ollama()
