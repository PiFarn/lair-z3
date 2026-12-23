import json
import os
import subprocess
import time
import urllib.request
from typing import Dict, List

WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(WORKER_DIR, "best_model.json")
ENV_FILE = os.path.join(WORKER_DIR, "model.env")
OLLAMA_URL = "http://127.0.0" + ".1:11434/api/generate"

CANDIDATE_MODELS = [
    "pifarn-lair:3b",
    "pifarn-lair-3b",
    "qwen3-coder:7b",
    "devstral:7b",
    "qwen2.5-coder:7b",
    "qwen3-coder:3b",
    "ministral-3b",
    "qwen2.5-coder:3b",
]

BENCH_PROMPTS = [
    "Write only a pure Python function `clamp_fee(amount: float, fee_bps: float) -> float` with type hints that returns 0.0 if amount <= 0 or fee_bps < 0, else amount * (fee_bps / 10000.0). No markdown.",
    "Write only a pure Python function `safe_ratio(num: float, den: float) -> float` with type hints that returns 0.0 if den == 0 else num / den. No markdown.",
]

def installed_models() -> List[str]:
    out = subprocess.check_output(["ollama", "list"], text=True)
    return [line.split()[0] for line in out.strip().splitlines()[1:] if line.strip()]

def score_model(model: str) -> Dict[str, object]:
    passed = 0
    t0 = time.perf_counter()
    for prompt in BENCH_PROMPTS:
        payload = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}).encode()
        req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=360.0) as resp:
                txt = json.loads(resp.read().decode()).get("response", "")
                if "def " in txt and "return" in txt:
                    passed += 1
        except Exception:
            pass
    dt = round(time.perf_counter() - t0, 2)
    return {"model": model, "passed": passed, "total": len(BENCH_PROMPTS), "latency_sec": dt}

def evaluate_and_select() -> Dict[str, object]:
    avail = installed_models()
    results = [score_model(m) for m in CANDIDATE_MODELS if m in avail]
    results.sort(key=lambda x: (x["passed"], -x["latency_sec"]), reverse=True)
    best = results[0] if results else {"model": "qwen2.5-coder:3b", "passed": 0, "total": 2, "latency_sec": 0.0}
    report = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selected_model": best["model"], "benchmark": results}
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(ENV_FILE, "w", encoding="utf-8") as ef:
        ef.write(f"LAIR_MODEL={best['model']}\n")
    return report

if __name__ == "__main__":
    print(json.dumps(evaluate_and_select(), indent=2))
