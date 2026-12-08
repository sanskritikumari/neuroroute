#!/usr/bin/env bash
# Reproduce NeuroRoute end to end in one command, from a fresh clone:
#   install dependencies → generate the dataset → tune on dev → benchmark on test → all plots + reports → dashboard
#
#   scripts/reproduce.sh                 # mock mode (no API keys, deterministic, ~1 min after install), then the app
#   scripts/reproduce.sh --live          # real APIs (keys in .env); asks before spending money
#
# Options
#   --live          use the real APIs instead of the simulator (costs money; asks first unless --yes)
#   --yes           don't ask for confirmation in --live mode
#   --no-venv       install into the current Python instead of ./.venv
#   --skip-install  don't install anything (dependencies already present)
#   --skip-tune     keep the committed data/tuned.json instead of re-tuning on the dev split
#   --chroma        retrieve with chromadb (installs it; downloads an embedding model) instead of the deterministic
#                   TF-IDF index the committed results were produced with; numbers will differ from the README
#   --no-app        stop after the reports instead of launching the dashboard
#   --app-check     start the dashboard headless, check that it serves, stop it (for CI)
#   -h, --help      show this help
#
# Environment: PYTHON (interpreter to use; default: the first of python3.12 / python3.11 / python3 that is >= 3.11),
#              PORT (dashboard port, default 8501).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE=mock; YES=0; VENV=1; INSTALL=1; TUNE=1; APP=run; RAG=tfidf
PORT="${PORT:-8501}"
SYSTEMS="always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute,learned_router,neuroroute_learned"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
for arg in "$@"; do
  case "$arg" in
    --live) MODE=live ;;
    --yes|-y) YES=1 ;;
    --no-venv) VENV=0 ;;
    --skip-install) INSTALL=0 ;;
    --skip-tune) TUNE=0 ;;
    --chroma) RAG=chroma ;;
    --no-app) APP=none ;;
    --app-check) APP=check ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
  esac
done

# ------------------------------------------------------------------ helpers
if [ -t 1 ]; then B=$'\033[1m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; N=$'\033[0m'; else B=; G=; Y=; R=; N=; fi
STEP=0; T0=$SECONDS
step() { STEP=$((STEP + 1)); printf '\n%s[%d/7] %s%s\n' "$B" "$STEP" "$1" "$N"; }
ok()   { printf '%s  ✓ %s%s\n' "$G" "$1" "$N"; }
warn() { printf '%s  ! %s%s\n' "$Y" "$1" "$N"; }
die()  { printf '%s  ✗ %s%s\n' "$R" "$1" "$N" >&2; exit 1; }

py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; }

# ------------------------------------------------------------------ 1. Python + dependencies
step "Python and dependencies"
if [ -n "${PYTHON:-}" ]; then
  py_ok "$PYTHON" || die "PYTHON=$PYTHON is missing or older than 3.11"
  BASE_PY="$PYTHON"
else
  BASE_PY=""
  for cand in python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand"; then BASE_PY="$cand"; break; fi
  done
  [ -n "$BASE_PY" ] || die "Python 3.11 or 3.12 is required (set PYTHON=/path/to/python)"
fi
ok "$("$BASE_PY" --version) ($(command -v "$BASE_PY" || echo "$BASE_PY"))"
"$BASE_PY" -c 'import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)' \
  || warn "CI tests Python 3.11 and 3.12; newer versions should work but are untested"

if [ "$VENV" = 1 ]; then
  if [ ! -x .venv/bin/python ]; then
    "$BASE_PY" -m venv .venv || die "could not create .venv (on Debian/Ubuntu: apt install python3-venv), or use --no-venv"
    ok "created .venv"
  fi
  PY="$ROOT/.venv/bin/python"
else
  PY="$BASE_PY"
fi

if [ "$INSTALL" = 1 ]; then
  "$PY" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || warn "could not upgrade pip (continuing with the installed one)"
  REQ=requirements.txt
  if [ "$RAG" = tfidf ]; then             # chromadb (+ onnxruntime, an embedding model) isn't used: skip it
    REQ="$(mktemp)"; grep -v '^chromadb' requirements.txt > "$REQ"
  fi
  "$PY" -m pip install --quiet -r "$REQ" || die "pip install failed (no network? try --skip-install if the packages are already installed)"
  ok "installed requirements.txt$( [ "$RAG" = tfidf ] && echo " (without chromadb)") into $("$PY" -c 'import sys; print(sys.prefix)')"
else
  ok "skipping install (--skip-install)"
fi
"$PY" -c 'import pandas, numpy, matplotlib' 2>/dev/null || die "pandas / numpy / matplotlib are missing: run without --skip-install"
command -v tesseract >/dev/null 2>&1 && ok "tesseract found (image questions use local OCR)" \
  || warn "tesseract not found: image questions will report OCR unavailable (optional: apt install tesseract-ocr)"

# ------------------------------------------------------------------ mode
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 RAG_BACKEND="$RAG"
if [ "$RAG" = chroma ]; then
  "$PY" -c 'import chromadb' 2>/dev/null || die "--chroma needs chromadb: run without --skip-install"
  warn "retrieval: chromadb (results will differ from the committed TF-IDF ones)"
else
  ok "retrieval: deterministic TF-IDF index (as the committed results; --chroma for chromadb)"
fi
if [ "$MODE" = live ]; then
  [ -f .env ] || die "--live needs a .env with GROQ_API_KEY and GEMINI_API_KEY (cp .env.example .env)"
  export LLM_PROVIDER=live
  "$PY" - <<'EOF' || die "no API keys in .env: add GROQ_API_KEY and GEMINI_API_KEY, or run without --live"
import os, sys
import config  # noqa: F401  (loads .env)
sys.exit(0 if (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) else 1)
EOF
  if [ "$YES" != 1 ]; then
    echo
    echo "  --live calls the real APIs: tuning on 72 dev questions, then 8 systems x 108 test questions, plus judge"
    echo "  calls and the adaptive-threshold run. Cost depends on your models and prices in .env. Calls are cached in"
    echo "  cache/llm_calls.sqlite, so a rerun costs nothing."
    if [ -t 0 ]; then read -r -p "  Spend API credits now? [y/N] " ans; else ans=n; fi
    [ "$ans" = y ] || [ "$ans" = Y ] || die "cancelled (pass --yes to skip this question)"
  fi
  MOCK_FLAG=""; DOCS_FLAG=""
  ok "LIVE mode: real API calls"
else
  export LLM_PROVIDER=mock
  MOCK_FLAG="--mock"; DOCS_FLAG="--allow-mock"
  ok "MOCK mode: deterministic simulated models, every result labelled SIMULATED (use --live for real APIs)"
fi

# ------------------------------------------------------------------ 2. dataset
step "Generate the dataset"
"$PY" eval/build_kb.py                 # fictional private knowledge base → data/docs/
"$PY" eval/build_eval_dataset.py       # 180 questions (validated) → eval/dataset.json
"$PY" eval/build_synthetic.py          # 400 routing-labelled questions → eval/synthetic_dataset.json
"$PY" eval/splits.py                   # stratified 40/60 dev/test → eval/splits.json
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git diff --quiet -- data/docs eval/dataset.json eval/synthetic_dataset.json eval/splits.json; then
    ok "regenerated dataset is identical to the committed one"
  else
    warn "regenerated dataset differs from the committed one (git diff --stat data/docs eval/):"
    git diff --stat -- data/docs eval/dataset.json eval/synthetic_dataset.json eval/splits.json | sed 's/^/      /'
  fi
fi

# ------------------------------------------------------------------ 3. tune on dev
step "Tune thresholds and gates on the dev split"
if [ "$TUNE" = 1 ]; then
  "$PY" scripts/tune.py $MOCK_FLAG
  "$PY" scripts/tier_costs.py $MOCK_FLAG >/dev/null && ok "logged per-tier cost and latency on dev → data/tier_costs.json"
  RAG_BACKEND="$RAG" "$PY" scripts/train_learned_router.py $MOCK_FLAG --refresh | tail -3 && ok "learned router trained on dev → data/learned_router.json"
else
  [ -f data/tuned.json ] && ok "keeping the committed data/tuned.json (--skip-tune)" || warn "no data/tuned.json: using config.py defaults"
fi

# ------------------------------------------------------------------ 4. benchmark on test
step "Benchmark on the held-out test split (5 systems + 2 learned routers + 4 ablations)"
[ -f data/learned_router.json ] || RAG_BACKEND="$RAG" "$PY" scripts/train_learned_router.py $MOCK_FLAG | tail -3
"$PY" eval/run_benchmark.py --split test --systems "$SYSTEMS" --ablations --plots

# ------------------------------------------------------------------ 5. plots and analyses
step "Plots and analyses"
cp results/benchmark/latest/plots/*.png results/
"$PY" scripts/failure_analysis.py
"$PY" scripts/adaptive_vs_static.py $MOCK_FLAG
RAG_BACKEND="$RAG" "$PY" eval/run_benchmark.py --public --systems "$SYSTEMS" >/dev/null && ok "public subsets → results/public_*.csv"
RAG_BACKEND="$RAG" "$PY" eval/tier_outcomes.py $MOCK_FLAG --public >/dev/null && ok "every rung on every question → results/tier_outcomes.csv"
"$PY" scripts/bandit_regret.py >/dev/null && ok "contextual bandit regret → results/bandit_regret.png"
"$PY" scripts/claims_eval.py >/dev/null && ok "claim-level verification eval → results/claims_eval.json"
ok "charts in results/: $(cd results && ls ./*.png | sed 's|./||' | tr '\n' ' ')"

# ------------------------------------------------------------------ 6. docs
step "README results, pitch and demo script"
"$PY" scripts/make_docs.py $DOCS_FLAG

# ------------------------------------------------------------------ summary
printf '\n%sDone in %ds.%s Outputs:\n' "$B" $((SECONDS - T0)) "$N"
echo "  results/summary.csv, results/per_query.csv   the numbers ($( [ "$MODE" = mock ] && echo SIMULATED || echo live ))"
echo "  results/*.png                                charts (Pareto, latency, calibration, ablation, adaptive vs static)"
echo "  results/failure_analysis.md                  worst failures by cause"
echo "  README.md, docs/PITCH.md, docs/DEMO_SCRIPT.md   regenerated from summary.csv"

# ------------------------------------------------------------------ 7. dashboard
step "Dashboard"
if [ "$APP" != none ]; then
  "$PY" -c 'import streamlit' 2>/dev/null || die "streamlit is not installed: run without --skip-install (or pip install -r requirements.txt)"
fi
case "$APP" in
  none)
    ok "skipped (--no-app). Start it with: $PY -m streamlit run app.py" ;;
  check)
    LOG="$(mktemp)"
    "$PY" -m streamlit run app.py --server.headless true --server.port "$PORT" >"$LOG" 2>&1 &
    PID=$!
    trap 'kill $PID 2>/dev/null || true' EXIT
    if "$PY" - "$PORT" <<'EOF'
import sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/_stcore/health"
for _ in range(60):
    try:
        if urllib.request.urlopen(url, timeout=2).read().strip() == b"ok":
            sys.exit(0)
    except Exception:
        time.sleep(1)
sys.exit(1)
EOF
    then ok "dashboard served on port $PORT (health check ok); stopped"
    else cat "$LOG" >&2; die "dashboard did not come up on port $PORT within 60 s"
    fi ;;
  run)
    ok "http://localhost:$PORT   (Ctrl+C to stop)"
    exec "$PY" -m streamlit run app.py --server.port "$PORT" ;;
esac
