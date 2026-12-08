# Running NeuroRoute as a service

## HTTP API (OpenAI-compatible)

```bash
make api                                   # uvicorn api:app on http://127.0.0.1:8000
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
r = client.chat.completions.create(model="neuroroute",
                                   messages=[{"role": "user", "content": "What is the refund window for Helix Atlas Pro?"}],
                                   extra_body={"neuroroute": {"max_cost_usd": 0.002}})    # optional caps
r.choices[0].message.content
r.model_extra["neuroroute"]    # path, final tier, confidence, risk, cost, latency, escalations,
                               # human-review status, claims (RAG answers), cache_hit, simulated
```

| Endpoint | Returns |
|---|---|
| `POST /v1/chat/completions` | an OpenAI `chat.completion` plus the `neuroroute` field above. The last user message is routed; one image as a `data:` URL |
| `GET /health` | status, mode (mock = simulated), models, limits |
| `GET /metrics` | requests by endpoint and status; queries, average cost and p95 latency per route; semantic-cache hits, hit rate and $ saved; escalation, review, budget and timeout counts |

Limits (env `API_*`): 1 MB body, 64 messages, 8,000 characters, 5 MB image, 8 requests in flight, 30 s timeout.
Errors use OpenAI's error shape. No authentication: put it behind your own gateway, or keep it on localhost.

## Semantic cache and provider fallback

* **Semantic cache** (`components/semantic_cache.py`): a near-identical, low-risk question answered confidently
  before is answered again at $0. Similarity ≥ 0.95, same numbers and key words, risk below the gate.
  High-risk questions are never cached. On by default (`SEMANTIC_CACHE=false` to switch off).
* **Fallback** (`components/providers.py`): each call is retried with backoff on 429, 5xx and timeouts, then sent
  to the other provider (Groq ⇄ Gemini). Configuration errors (missing key, 400 / 401 / 403 / 404) are not failed
  over.

## Docker

```bash
docker compose up --build        # API on :8000 and the dashboard on :8501, mock mode, ports on 127.0.0.1 only
LLM_PROVIDER=live GROQ_API_KEY=… GEMINI_API_KEY=… docker compose up    # live
```

One image (`Dockerfile`: python 3.12-slim, Tesseract, pinned requirements without chromadb, non-root) runs as two
services (`docker-compose.yml`) with healthchecks and a shared run log, so API queries appear in the dashboard's
Logs tab.

## CI (`.github/workflows/ci.yml`)

| Job | What |
|---|---|
| test | pytest (about 640 tests) + the 5-query smoke test, Python 3.11 and 3.12, mock mode |
| reproduce | `scripts/reproduce.sh` from a fresh checkout; regenerated results must match the committed ones |
| regression | a fresh simulated benchmark on test; fails if accuracy drops or cost rises > 5 % against `results/baseline_summary.csv` |
| docker | `docker compose up --build --wait`, then /health, a chat completion, /metrics and the dashboard |

## Live mode

```bash
cp .env.example .env              # add GROQ_API_KEY and GEMINI_API_KEY
python scripts/health_check.py     # keys, models, components, the demo queries: should end with READY
scripts/reproduce.sh --live       # tune on dev, benchmark on test, regenerate every document (asks before spending)
```

Every LLM call goes through a disk cache (`cache/llm_calls.sqlite`), so a rerun costs $0.
