# Verification log

```text
$ python -m mlops.pipeline_gates
data-quality: PASS
model: PASS
output: PASS
Exit status 0
```

```text
$ python -m mlops.pipeline_gates --simulate-failure
data-quality: FAIL Constant features ['items']
model: PASS
output: PASS
Exit status 1
```

```text
$ python tests/api_checks.py
Browser dashboard and seven report routes passed.
API: 6 routes, 422 case, 5-row offline agreement, and injection refusal passed
API: saved cancellation threshold and decision flags passed
Monitoring counters and latency percentiles for the final 200 requests: {'predictions': 210, 'errors': 1, 'last_100_flagged_share': 0.4, 'latency_ms': {'p50': 20.39484999841079, 'p95': 31.712980012525804, 'p99': 39.17108499561424}}
Last 20 log rows:
{"timestamp": "2026-12-09T10:11:38.311908+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 49.70294222089637}, "confidence": 0.9670846394984326, "latency_ms": 26.967400044668466}
{"timestamp": "2026-12-09T10:11:38.348596+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.22219513902240312, "flag": 1}, "confidence": 0.7778048609775969, "latency_ms": 23.75180000672117}
{"timestamp": "2026-12-09T10:11:38.377307+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 58.95513179259419}, "confidence": 0.9670846394984326, "latency_ms": 22.135399980470538}
{"timestamp": "2026-12-09T10:11:38.418216+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.007393481527545696, "flag": 0}, "confidence": 0.9926065184724543, "latency_ms": 26.45860001211986}
{"timestamp": "2026-12-09T10:11:38.447469+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 58.506726248385064}, "confidence": 0.9670846394984326, "latency_ms": 24.66709999134764}
{"timestamp": "2026-12-09T10:11:38.484636+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.021159028047002478, "flag": 0}, "confidence": 0.9788409719529976, "latency_ms": 24.706399999558926}
{"timestamp": "2026-12-09T10:11:38.514889+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 57.117706992031444}, "confidence": 0.9670846394984326, "latency_ms": 23.424500017426908}
{"timestamp": "2026-12-09T10:11:38.547267+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.009651309937787515, "flag": 0}, "confidence": 0.9903486900622125, "latency_ms": 23.658999998588115}
{"timestamp": "2026-12-09T10:11:38.578992+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 35.29293460541114}, "confidence": 0.9670846394984326, "latency_ms": 22.23320002667606}
{"timestamp": "2026-12-09T10:11:38.612552+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.5354904520606186, "flag": 1}, "confidence": 0.5354904520606186, "latency_ms": 24.865099985618144}
{"timestamp": "2026-12-09T10:11:38.647681+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 49.70294222089637}, "confidence": 0.9670846394984326, "latency_ms": 30.746700009331107}
{"timestamp": "2026-12-09T10:11:38.686784+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.22219513902240312, "flag": 1}, "confidence": 0.7778048609775969, "latency_ms": 25.30280000064522}
{"timestamp": "2026-12-09T10:11:38.716785+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 58.95513179259419}, "confidence": 0.9670846394984326, "latency_ms": 20.52459999686107}
{"timestamp": "2026-12-09T10:11:38.744291+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.007393481527545696, "flag": 0}, "confidence": 0.9926065184724543, "latency_ms": 18.246499996166676}
{"timestamp": "2026-12-09T10:11:38.779293+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 58.506726248385064}, "confidence": 0.9670846394984326, "latency_ms": 26.51489997515455}
{"timestamp": "2026-12-09T10:11:38.811597+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.021159028047002478, "flag": 0}, "confidence": 0.9788409719529976, "latency_ms": 26.07640001224354}
{"timestamp": "2026-12-09T10:11:38.836044+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 57.117706992031444}, "confidence": 0.9670846394984326, "latency_ms": 18.34840001538396}
{"timestamp": "2026-12-09T10:11:38.860554+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.009651309937787515, "flag": 0}, "confidence": 0.9903486900622125, "latency_ms": 15.265500056557357}
{"timestamp": "2026-12-09T10:11:38.885778+00:00", "endpoint": "/predict/eta", "model_version": "1.0", "prediction": {"eta_minutes": 35.29293460541114}, "confidence": 0.9670846394984326, "latency_ms": 17.02209998620674}
{"timestamp": "2026-12-09T10:11:38.910274+00:00", "endpoint": "/predict/cancel-risk", "model_version": "1.0", "prediction": {"cancel_probability": 0.5354904520606186, "flag": 1}, "confidence": 0.5354904520606186, "latency_ms": 15.976900001987815}
Exit status 0
```

```text
$ python scripts/partE_responsible_ai.py
Responsible AI: five-city selection ratio 0.6681; shifted distance PSI 4.8939
Exit status 0
```

## Interpretation

| Metric | Latency (ms) |
| --- | ---: |
| P50 | 20.395 |
| P95 | 31.713 |
| P99 | 39.171 |

P99 exposes slow tail requests that affect some customers even when average latency is low. The minority-share gate is configurable so a genuinely rare event can pass a prevalence floor set for its own baseline.

## Packaging verification

Docker was unavailable on this host. Image build could not be executed. The Dockerfile is included.

Local Uvicorn verification:

```text
$ python -m uvicorn app.main:app --host 127.0.0.1 --port 63014
GET /health HTTP 200 {"status":"ok"}
```

## GitHub-hosted Linux Docker verification

The container build, API tests, and default container startup passed on 10 December 2026 in GitHub Actions run 48593178079 for commit `1628835b9e2827aa7fc5f4e8f12ae53446fb49bc`. This run used the image's default TF-IDF retrieval fallback. The intentional constant-feature test exited with status 1 and the valid release gates exited with status 0.

```text
Support settings: Dense TF-IDF, threshold 0.30
data-quality: PASS
model: PASS
output: PASS
data-quality: FAIL Constant features ['items']
model: PASS
output: PASS
Browser dashboard and seven report routes passed.
API: 6 routes, 422 case, 5-row offline agreement, and injection refusal passed
API: saved cancellation threshold and decision flags passed
Monitoring counters and latency percentiles for the final 200 requests: {'predictions': 210, 'errors': 1, 'last_100_flagged_share': 0.4, 'latency_ms': {'p50': 6.633996000005027, 'p95': 9.394335349986704, 'p99': 16.98690537002022}}
{"status":"ok"}Default container served expected policy ZPOL-GC-04
Support settings: Dense TF-IDF, threshold 0.30
```

## Fresh-checkout MiniLM review verification

GitHub Actions run 49494618516 built the container, downloaded the pinned dense and re-ranking MiniLM encoders, rebuilt the index, and ran the full Part D evaluator using the committed independent ratings. The regenerated report reproduced the following result:

```text
Mean absolute difference 0.375; within one point 100.0%.
```
