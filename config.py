import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RAW_LOG = RESULTS / "raw.jsonl"

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
HOST = HOST if HOST.startswith("http") else "http://" + HOST

MODELS = ["gemma4:31b", "qwen3.5:27b"]

BASE_OPTIONS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": 42,
    "num_ctx": 8192,
}
