# NeuroRoute: make install | test | benchmark | app | reproduce        (make help lists everything)
#
#   make install    creates .venv with Python 3.11+ and installs the pinned requirements into it
#   make app        the dashboard; every other target also uses .venv when it exists
#
# LLM_PROVIDER=auto uses the APIs when keys are set in .env and the simulator otherwise.
# Force one with e.g.  make benchmark LLM_PROVIDER=mock. Use another interpreter with PYTHON=/path/to/python.

VENV         ?= .venv
# the interpreter that creates the venv: the first Python >= 3.11 found (3.12 and 3.11 are the tested versions)
BOOTSTRAP    ?= $(shell for p in python3.12 python3.11 python3.13 python3; do command -v $$p >/dev/null 2>&1 && $$p -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null && echo $$p && break; done)
PYTHON       ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
LLM_PROVIDER ?= auto
SPLIT        ?= test
export LLM_PROVIDER

.DEFAULT_GOAL := help
.PHONY: help install test benchmark public evals demo theme app reproduce tune docs projection api healthcheck regression docker clean

help:  ## list the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  make %-12s %s\n", $$1, $$2}'

install:  ## create .venv (Python 3.11+) and install the pinned dependencies into it; creates .env
	@test -n "$(BOOTSTRAP)" || { echo "Python 3.11 or newer is required (python3.12 or python3.11 recommended)"; exit 1; }
	@test -x $(VENV)/bin/python || { echo "creating $(VENV) with $$($(BOOTSTRAP) --version)"; $(BOOTSTRAP) -m venv $(VENV) || { \
	  rm -rf $(VENV); echo "could not create $(VENV). On Debian / Ubuntu install the venv module first:" \
	  "sudo apt install $(BOOTSTRAP)-venv   (then rerun make install)"; exit 1; }; }
	$(VENV)/bin/python -m pip install --quiet --upgrade pip
	$(VENV)/bin/python -m pip install --quiet -r requirements.txt
	@test -f .env || { cp .env.example .env && echo "created .env from .env.example (no keys: everything runs in mock mode, labelled SIMULATED)"; }
	@echo "installed. Next: make app   (dashboard on http://localhost:8501)   ·   make test   ·   make api"

test:  ## offline test suite + 5-query smoke test, always in mock mode (no API keys used)
	LLM_PROVIDER=mock $(PYTHON) -m pytest -q
	LLM_PROVIDER=mock $(PYTHON) scripts/smoke_test.py

benchmark:  ## 5 systems + 2 learned routers + 4 ablations on the held-out split, charts, then the README results
	@test -f data/learned_router.json || RAG_BACKEND=$${RAG_BACKEND:-tfidf} $(PYTHON) scripts/train_learned_router.py
	RAG_BACKEND=$${RAG_BACKEND:-tfidf} $(PYTHON) eval/run_benchmark.py --split $(SPLIT) --systems always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute,learned_router,neuroroute_learned --ablations --plots
	cp results/benchmark/latest/plots/*.png results/
	$(PYTHON) scripts/make_docs.py --allow-mock    # simulated numbers are stamped NOT REAL in every document

reproduce:  ## everything from scratch: install, dataset, tune, benchmark, plots, docs, then the app (mock)
	scripts/reproduce.sh

app:  ## the Streamlit dashboard on http://localhost:8501 (Live Router, Benchmark, Logs)
	@echo "open http://localhost:8501   ($$(LLM_PROVIDER=$(LLM_PROVIDER) $(PYTHON) -c 'from config import load_config; print(load_config().mode)' 2>/dev/null || echo '?') mode)"
	$(PYTHON) -m streamlit run app.py --browser.gatherUsageStats false --server.headless true

tune:  ## tune on dev only: thresholds -> data/tuned.json, tier costs -> data/tier_costs.json, learned router
	$(PYTHON) scripts/tune.py
	$(PYTHON) scripts/tier_costs.py
	RAG_BACKEND=$${RAG_BACKEND:-tfidf} $(PYTHON) scripts/train_learned_router.py --refresh

api:  ## OpenAI-compatible HTTP API on :8000 (POST /v1/chat/completions, GET /health, GET /metrics)
	$(PYTHON) -m uvicorn api:app --host 127.0.0.1 --port 8000

projection:  ## cost per 1k per system and projected monthly savings at an assumed query mix (scripts/projection.py)
	$(PYTHON) scripts/projection.py

public:  ## benchmark the public subsets (GSM8K, Natural Questions, PubMedQA) -> results/public_*.csv, README table
	RAG_BACKEND=$${RAG_BACKEND:-tfidf} $(PYTHON) eval/run_benchmark.py --public --systems always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute,learned_router,neuroroute_learned
	$(PYTHON) scripts/make_docs.py --allow-mock

evals:  ## outcome table (own + public), bandit regret, claim-verification eval, then the README blocks
	RAG_BACKEND=$${RAG_BACKEND:-tfidf} $(PYTHON) eval/tier_outcomes.py --public
	$(PYTHON) scripts/bandit_regret.py
	$(PYTHON) scripts/claims_eval.py
	$(PYTHON) scripts/make_docs.py --allow-mock

demo:  ## re-record docs/media/demo.mp4 and demo.gif from the dashboard (needs playwright + ffmpeg)
	scripts/demo/make_demo.sh

regression:  ## fresh simulated benchmark on test, then fail if accuracy drops or cost rises > 5% vs results/baseline_summary.csv
	LLM_PROVIDER=mock LLM_CACHE=false RAG_BACKEND=tfidf $(PYTHON) eval/run_benchmark.py --split test --refresh --systems always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute --out /tmp/neuroroute-regression
	$(PYTHON) scripts/regression_check.py --current /tmp/neuroroute-regression/latest/summary.csv

theme:  ## regenerate .streamlit/config.toml from ui/theme.py and print the contrast report
	$(PYTHON) -m ui.theme --write-config --check

docker:  ## API (:8000) and dashboard (:8501) in Docker, mock mode
	docker compose up --build

healthcheck:  ## check keys, models, components and the demo queries before a demo
	$(PYTHON) scripts/health_check.py

clean:  ## remove caches and logs (keeps .env, results/ and the LLM cache)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache logs    # (.venv is kept: rm -rf .venv to reinstall from scratch)
