# Assets

The README and brand assets, one naming scheme: `neuroroute-<what>[-<size>].<ext>`. All of them are made by
`scripts/brand/make_assets.py`: nothing here is edited by hand.

| File | What |
|---|---|
| `neuroroute-logo.svg` | The mark: a four-point anzac star on a blackcurrant tile, reached by a two-node routing path (the cheap path climbing to a confident answer). Scalable; `ui/brand.py` draws it from the palette tokens. |
| `neuroroute-logo-512.png` | The mark as a 512 px PNG (transparent corners). |
| `neuroroute-favicon.svg`, `-32.png`, `-180.png`, `.ico` | The favicon: the star alone on the tile (the routing path is too fine at 16–32 px). `-32.png` is the dashboard's page icon; `-180.png` is the touch icon; the `.ico` holds 16, 32, 48 and 64 px. |
| `neuroroute-hero.png` | A banner for slides and the repo's social preview (1600 × 520): the mark, the name, the one-line promise and the escalation ladder. |
| `neuroroute-screenshot-landing.png` | The landing view before any query. |
| `neuroroute-screenshot-easy.png` | **Easy path**: "What is the capital of Canada?" answered by the small model on the first try, with the cheap-path banner. |
| `neuroroute-screenshot-escalation.png` | **Escalation**: "What is the capital of France?": the small model is at 0.24, so it climbs to retrieval + the medium model. The ESCALATED banner, the comparison and the graph. |
| `neuroroute-screenshot-review.png` | **Human review**: a drug-dose question under a $0.0005 cap. It can't afford the verified top tier, and its best answer (0.86) is below the 0.88 bar, so it is held back with NEEDS HUMAN REVIEW. |
| `neuroroute-live-router.gif` | Shown in the README under the headline. The live router: one click (Risky medical); the stages tick through while the graph fills in node by node, then the result. About 9 s, 960 px, 10 fps. |
| `neuroroute-architecture.png` | The routing loop for slides (dark, top to bottom; the README keeps the full mermaid diagram). `python scripts/brand/render_architecture.py --mermaid-js <path to mermaid.min.js>` (after `npm install mermaid@11`). |
| `neuroroute-screenshot-logs.png` | The Logs tab after five example cards: every query with its path, models, confidence, cost and latency. |

Every screenshot is from the real dashboard in mock mode, so everything in them is labelled **SIMULATED**.

```bash
python scripts/brand/make_assets.py brand                  # logo, favicon, hero (no app needed)
# the screenshots need the app running in mock mode with a fresh semantic cache (or they show cache hits):
LLM_PROVIDER=mock SEMANTIC_CACHE_PATH=/tmp/sc.sqlite streamlit run app.py --server.port 8610 &
python scripts/brand/make_assets.py shots --url http://localhost:8610
```
