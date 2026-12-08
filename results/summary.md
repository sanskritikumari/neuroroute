# NeuroRoute benchmark (mock mode, 108 queries)

**Split: test** (held out: never used for tuning) · thresholds/gates tuned on dev (2026-12-08 19:52)

> **SIMULATED**: LLM_PROVIDER=mock. Simulated models, no API calls; these numbers are not real.

| System | Accuracy | Easy | Moderate | High-risk | Avg cost | Avg latency | p95 latency | Escalation rate | Router overhead (cost) | Router overhead (latency) | Misroute rate | Human review | Review: truly wrong | Review: wrongly flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always_small | 60.2% | 94% | 33% | 53% | $0.000025 | 170 ms | 189 ms | 0.0% | 0.0% | 0.0% | 56.9% | 0 | 0 | 0 |
| always_large | 67.6% | 100% | 50% | 53% | $0.002424 | 1,908 ms | 2,146 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| fixed_rag_large | 91.7% | 100% | 94% | 81% | $0.002602 | 1,923 ms | 2,171 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| kitchen_sink | 93.5% | 100% | 100% | 81% | $0.002725 | 2,624 ms | 2,880 ms | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| neuroroute | 96.3% | 100% | 97% | 92% | $0.001332 | 1,363 ms | 4,720 ms | 43.5% | 3.9% | 14.4% | 2.8% | 11 | 1 | 10 |
| learned_router | 82.4% | 100% | 81% | 67% | $0.000483 | 1,037 ms | 2,290 ms | 0.0% | 10.8% | 19.0% | 8.3% | 0 | 0 | 0 |
| neuroroute_learned | 93.5% | 100% | 94% | 86% | $0.001616 | 1,573 ms | 4,719 ms | 13.0% | 3.2% | 12.5% | 0.0% | 11 | 3 | 8 |
| neuroroute_no_confidence | 83.3% | 94% | 72% | 83% | $0.000725 | 899 ms | 2,799 ms | 0.0% | 7.2% | 21.9% | 20.8% | 10 | 1 | 9 |
| neuroroute_no_escalation | 82.4% | 94% | 72% | 81% | $0.000853 | 950 ms | 2,816 ms | 0.0% | 6.1% | 20.6% | 20.8% | 9 | 2 | 7 |
| neuroroute_no_risk | 94.4% | 100% | 97% | 86% | $0.000175 | 770 ms | 1,622 ms | 56.5% | 29.7% | 25.5% | 5.6% | 0 | 0 | 0 |
| neuroroute_no_graph | 91.7% | 100% | 89% | 86% | $0.001511 | 1,494 ms | 4,848 ms | 52.8% | 3.4% | 13.1% | 6.9% | 12 | 3 | 9 |

| System | Accuracy vs always_large | Cost reduction vs always_large | Latency reduction vs always_large |
|---|---|---|---|
| always_small | 89.0% | 99.0% | 91.1% |
| always_large | 100.0% | 0.0% | 0.0% |
| fixed_rag_large | 135.6% | -7.3% | -0.8% |
| kitchen_sink | 138.4% | -12.4% | -37.5% |
| neuroroute | 142.5% | 45.1% | 28.6% |
| learned_router | 121.9% | 80.1% | 45.7% |
| neuroroute_learned | 138.4% | 33.3% | 17.6% |
| neuroroute_no_confidence | 123.3% | 70.1% | 52.9% |
| neuroroute_no_escalation | 121.9% | 64.8% | 50.2% |
| neuroroute_no_risk | 139.7% | 92.8% | 59.6% |
| neuroroute_no_graph | 135.6% | 37.7% | 21.7% |
