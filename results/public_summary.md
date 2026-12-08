# NeuroRoute benchmark (mock mode, 180 queries)

**Split: public** (NOT the held-out test split: don't report these) · thresholds/gates tuned on dev (2026-12-08 19:52)

> **SIMULATED**: LLM_PROVIDER=mock. Simulated models, no API calls; these numbers are not real.

| System | Accuracy | Easy | Moderate | High-risk | Avg cost | Avg latency | p95 latency | Escalation rate | Router overhead (cost) | Router overhead (latency) | Misroute rate | Human review | Review: truly wrong | Review: wrongly flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always_small | 62.8% | 97% | 42% | 50% | $0.000033 | 170 ms | 189 ms | 0.0% | 0.0% | 0.0% | 54.2% | 0 | 0 | 0 |
| always_large | 83.3% | 97% | 80% | 73% | $0.002621 | 1,906 ms | 2,139 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| fixed_rag_large | 83.3% | 97% | 80% | 73% | $0.002752 | 1,913 ms | 2,144 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| kitchen_sink | 83.3% | 97% | 80% | 73% | $0.002904 | 2,645 ms | 2,867 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| neuroroute | 90.6% | 100% | 85% | 87% | $0.001649 | 1,596 ms | 4,640 ms | 46.7% | 3.7% | 12.4% | 5.8% | 29 | 6 | 23 |
| learned_router | 80.6% | 98% | 80% | 63% | $0.000639 | 1,161 ms | 2,246 ms | 0.0% | 9.6% | 17.0% | 16.7% | 0 | 0 | 0 |
| neuroroute_learned | 88.9% | 98% | 80% | 88% | $0.002197 | 1,893 ms | 4,717 ms | 7.2% | 2.8% | 10.4% | 0.0% | 32 | 5 | 27 |

| System | Accuracy vs always_large | Cost reduction vs always_large | Latency reduction vs always_large |
|---|---|---|---|
| always_small | 75.3% | 98.7% | 91.1% |
| always_large | 100.0% | 0.0% | 0.0% |
| fixed_rag_large | 100.0% | -5.0% | -0.4% |
| kitchen_sink | 100.0% | -10.8% | -38.8% |
| neuroroute | 108.7% | 37.1% | 16.2% |
| learned_router | 96.7% | 75.6% | 39.1% |
| neuroroute_learned | 106.7% | 16.2% | 0.7% |
