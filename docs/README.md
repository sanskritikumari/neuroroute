# NeuroRoute documentation

Start with the [project README](../README.md) (what it is, the 3-command quick start, results). Everything in this
folder goes deeper. **Numbers from mock mode are SIMULATED**; each page says which of its numbers are.

| Page | Read it for |
|---|---|
| [architecture.md](architecture.md) | How a query flows: semantic cache → estimator → graph → executor → confidence → escalation, and the interfaces |
| [benchmarks.md](benchmarks.md) | The benchmark: own dataset, the dev / test split, public subsets (GSM8K, Natural Questions, PubMedQA), the 5 % regression gate |
| [evaluation_method.md](evaluation_method.md) | How the numbers are produced: dataset, scoring, metric definitions, threats to validity |
| [learning.md](learning.md) | Everything that learns: tuned thresholds, the online threshold optimizer, the learned router, the contextual bandit |
| [claims.md](claims.md) | Claim-level verification of RAG answers, and how it is measured |
| [deployment.md](deployment.md) | The HTTP API, Docker, CI, live mode with API keys |
| [accessibility.md](accessibility.md) | WCAG audit: the contrast table for every text/background pair (UI, graph, charts, video), focus states, names, text alternatives, colour-alone review |
| [design_system.md](design_system.md) | System states (one colour, icon and label each) and the projector layout: type scale, fonts, 8px grid, header, two panels |
| [REFERENCE.md](REFERENCE.md) | Module by module: every setting, function and output, including the UI theme |
| [PITCH.md](PITCH.md) · [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | A 10-slide outline and a 4-minute demo script, generated from `results/summary.csv` |
| [PROGRESS.md](PROGRESS.md) | Build log: what each step changed, newest first |

## Media

| File | What |
|---|---|
| [media/demo.mp4](media/demo.mp4) | 70-second walkthrough of the dashboard: routing paths, claim checks, the high-risk path, the semantic cache, the savings meter, the learned router and the bandit (mock mode) |
| [assets/](assets/README.md) | Logo, favicon, the README hero banner, the screenshots (landing, easy path, escalation, human review) and the live-router GIF, all made by `scripts/brand/make_assets.py` |
| [media/demo.gif](media/demo.gif) | 10 seconds of the walkthrough: a high-risk question planned straight at two models and a verifier |
| [media/architecture.png](media/architecture.png) | Earlier diagram (light theme, before `ui/theme.py`); the README's architecture is the mermaid diagram |

The video and GIF are recorded from the real dashboard in a scripted browser session (`docs/media/README.md` says
how to re-record them).
