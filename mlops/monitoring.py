from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

import numpy as np

lock = Lock()
counts = {"predictions": 0, "errors": 0}
flagged = deque(maxlen=100)
latencies = deque(maxlen=10000)
LOG_PATH = Path("logs/predictions.jsonl")

def record(endpoint, result, confidence, latency_ms, version):
    with lock:
        entry = dict(timestamp=datetime.now(timezone.utc).isoformat(), endpoint=endpoint,
                     model_version=version, prediction=result, confidence=confidence, latency_ms=latency_ms)
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
        counts["predictions"] += 1
        latencies.append(latency_ms)
        if endpoint == "/predict/cancel-risk":
            flagged.append(result["flag"])

def error(endpoint, status_code, latency_ms, version):
    with lock:
        entry = dict(timestamp=datetime.now(timezone.utc).isoformat(), endpoint=endpoint,
                     model_version=version, prediction=None, confidence=None,
                     latency_ms=latency_ms, status_code=status_code)
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
        counts["errors"] += 1

def metrics(window=None):
    with lock:
        window_latencies = list(latencies)[-window:] if window else latencies
        return {**counts, "last_100_flagged_share": sum(flagged)/len(flagged) if flagged else 0,
                "latency_ms": dict(zip(("p50", "p95", "p99"), np.percentile(window_latencies, [50,95,99]).tolist())) if window_latencies else {}}
