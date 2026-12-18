# Zomato Order Intelligence Platform

This capstone uses the supplied synthetic dataset to estimate delivery time and cancellation risk, profile customer behaviour, recommend restaurants, and answer support policy questions through an API.

## Data dictionary

| Raw orders column | Meaning |
| --- | --- |
| order_id | Synthetic order identifier |
| customer_id | Join key to customers |
| restaurant_id | Join key to restaurants |
| order_ts | Order time as text in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format |
| city | City name with inconsistent case, stray spaces, and the alias Bangalore |
| items | Number of basket items |
| order_value_inr | Basket value in Indian rupees, sometimes stored as text such as `INR 1,240` |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Preparation time, treated as an estimate available to the model |
| rider_load | Number of orders assigned to the current dispatch candidate |
| weather | Clear, rain, heavy rain, or the missing marker NA |
| payment_mode | UPI, card, cash on delivery, or wallet |
| promo_used | Promotion used, coded 0 or 1 |
| delivery_time_min | Observed delivery duration and ETA regression target |
| cancelled | Cancellation target, coded 0 or 1 |
| refund_issued | Refund indicator, coded 0 or 1 and recorded after the outcome |

- `restaurants.csv` contains `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (1 to 3).
- `customers.csv` contains `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` for three hidden behavioural segments.
- `interactions.csv` contains `user_id`, `restaurant_id`, and `rating` (1 to 5). This separate recommendation panel uses its own user IDs.
- `tickets.csv` contains `ticket_id`, `text`, and `category` (delivery delay, refund, wrong item, payment failure, food quality, or account).
- `anomaly_truth.csv` contains the `order_id` values of 120 injected abnormal baskets (25 to 39 items, INR 14,000 to 40,000), used only to score anomaly detectors.
- `help_center.json` contains 18 policies with `doc_id` and `text`.
- `golden_set.json` contains 16 benchmark questions with the `expected_doc_id` for each answer.
- `train.csv` and `test.csv` are the frozen order splits. The imputed copies support the data audit.
- `oos_questions.json` contains eight deliberately unsupported questions for refusal evaluation.

### Generator reference

The supplied generator uses a gamma scale of 1.9 for order distance and gives a clean-order cancellation prevalence of about 6.5%. The saved models use the frozen splits produced from that generator.

## Reproduce from the repository root

Use Python 3.12 and install the pinned `requirements.txt` in a virtual environment. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
```

If script activation is disabled, invoke `.\.venv\Scripts\python.exe` in place of `python`. On Linux or macOS set `export PYTHONPATH=.` after activating the environment.

| Command | Result printed |
| --- | --- |
| `python data/generate_data.py` | `orders.csv rows: 12400`, with 12000 unique order IDs and 400 duplicate rows |
| `python scripts/partA_clean_and_audit.py` | `Cleaned 11,960 orders, train 9,568, test 2,392`, followed by the pandas–NumPy maximum difference |
| `python scripts/partB_eta.py` | `ETA: rank 31/31; final RMSE 4.9175; baseline 14.7496`, followed by the model size |
| `python scripts/partB_cancel.py` | `Cancel: Logistic, PR-AUC 0.3330, threshold 0.10`, followed by the metric and SHAP checks |
| `python scripts/partB_neural.py` | `Neural: 4289 parameters; checkpoint reload passed; 21 epochs` |
| `python scripts/partC_customer.py` | `Customer intelligence: K=3, anomaly winner Z-score, collaborative RMSE 1.0055` |
| `python scripts/partD_download_encoders.py` | `dense: sentence-transformers/all-MiniLM-L6-v2 downloaded`, followed by the cross-encoder download result |
| `python scripts/partD_build_index.py` | `Chroma policies 18, dimensions 384`, followed by the refund-filter result |
| `python scripts/partD_evaluate.py` | `Support: 100 tickets, 16 golden questions, MiniLM re-ranked, threshold 0.30` |
| `python scripts/partE_responsible_ai.py` | `Responsible AI: five-city selection ratio 0.6681; shifted distance PSI 4.8939` |
| `python -m mlops.pipeline_gates` | `data-quality: PASS`, `model: PASS`, and `output: PASS` |
| `python -m mlops.pipeline_gates --simulate-failure` | `data-quality: FAIL Constant features ['items']`, with expected exit code 1 |
| `python scripts/partD_evaluate.py --settings-only` | Selects serving settings for the active encoders without rewriting the support report |
| `python tests/api_checks.py` | `API: 6 routes, 422 case, 5-row offline agreement, and injection refusal passed`, followed by monitoring metrics |
| `python scripts/partE_verify.py` | Repeats the gate and API results, checks local Uvicorn, and writes `docs/verification_log.md` |

Run the commands top to bottom. The simulated failure is deliberate, so continue after it returns exit code 1. Runtime measurements and results using the retrieval fallbacks may differ.

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | Data generator, raw inputs, cleaned model splits, and support evaluation questions |
| `src/`, `scripts/` | Shared preprocessing and modelling code, and runnable scripts for Parts A through E |
| `models/`, `experiments/` | Fitted pipelines, neural checkpoint, decision thresholds, and ETA experiment history |
| `app/`, `guardrails/`, `prompts/` | FastAPI service, browser dashboard, and policy assistant controls |
| `mlops/`, `tests/` | Release gates, latency monitoring, drift checks, and API checks |
| `reports/`, `docs/` | Seven capstone reports, model cards, design decisions, and verification evidence |
| `requirements.txt`, `Dockerfile`, `start.ps1` | Pinned dependencies, CPU container definition, and local Windows launcher |

Encoder downloads, the Chroma index, and runtime logs are generated locally.

## Start the API

On Windows, run `powershell -ExecutionPolicy Bypass -File .\start.ps1` from the project root. It starts the local app and builds the support index if needed.

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the local server address printed by Uvicorn in a browser. The dashboard is at `/`, the health check is at `/health`, and the interactive API documentation is at `/docs`.

If you skip the optional MiniLM downloads, build the index with `python scripts/partD_build_index.py`, then run `python scripts/partD_evaluate.py --settings-only` before `python tests/api_checks.py`. This selects TF-IDF-compatible serving settings while preserving the checked-in MiniLM report.

The service loads the fitted models at startup. Build the Part D index and run the support evaluation to enable policy responses. Prediction requests use the order-time fields listed by `/info`. Support requests use a JSON object with one `question` string.

## Free local execution

The verified environment is CPython 3.12.16 with the versions in `requirements.txt`. The support retrieval pipeline was evaluated with quantised ONNX exports of all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 on CPU. If model files are unavailable, rebuild and evaluate with the TF-IDF or re-ranking fallback. The local language-model fallback supplies keyword triage, verbatim top-policy answers and an overlap judge. Both triage prompts therefore report the same keyword-stub predictions. The overlap judge is a proxy for policy agreement. To add the independent review, put your eight integer accuracy scores in a JSON array in `docs/human_answer_review.json`, in the order shown in the report, and rerun the Part D evaluation.

### Container startup

Run `docker build -t order-intelligence .` and then `docker run --rm -p 8000:8000 order-intelligence`. Startup builds the policy index and selects compatible retrieval settings before opening the API. The build context omits the encoder cache, so the default container uses the documented TF-IDF fallback. The startup evaluation writes serving settings without replacing the checked-in MiniLM report. Check support with a known policy question and verify the response includes the expected source ID.

For ETA logs, `confidence` is the aggregate validation share within ten minutes. For cancellation logs, it is the estimated cancellation probability. Read it alongside the probability cutoff and resulting flag.

Docker was unavailable on the verification host. The supplied Dockerfile documents the Linux CPU container setup, and the tested launch path is local Uvicorn. See `docs/verification_log.md` for the health check and verification results.
