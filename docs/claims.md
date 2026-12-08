# Claim-level verification

Answers built on retrieved documents are checked claim by claim (`components/claims.py`), on top of the
whole-answer grounding signal.

## Why

Grounding (`confidence.grounding_score`) asks how many of the answer's key words appear anywhere in the retrieved
text. That is one number for the whole answer: three correct sentences and one invented one can still score well,
and "60 days" scores almost as well as "45 days" when "days" is in the source.

## How

1. **Split** the answer into claims: sentences, then `;` clauses; filler ("I hope this helps") is dropped.
2. **Evidence:** for each claim, the retrieved sentence it rests on. A short answer ("45 days") is read with its
   question: the evidence is the sentence that best matches the *question*, and the answer is checked against it.
3. **Verdict:**

| Verdict | Meaning |
|---|---|
| ✓ supported | every number, and most of the claim's key words, are in the evidence sentence |
| ◐ partial | about half of the key words, numbers present |
| ✗ contradicted | the evidence is clearly about the same thing but states a different number of the same kind |
| ? unsupported | nothing retrieved backs it |

Contradictions are conservative. The sentence must cover at least 75 % of the question's key words, and the numbers
must be the same kind of quantity (days vs days, mg vs mg, % vs %, $ vs $). Support must come from the sentences
closest to the question: "Nimbus Pro: 90 days" does not support an answer about Nimbus Max. A false contradiction
would block a right answer; `tests/test_claims.py` keeps one such case, a paraphrased question whose words match
the *price* sentence better than the SLA sentence.

4. **Optional LLM recheck** (`CONF_CLAIM_LLM=true`, live mode only): claims the word check could not confirm are
   sent once, with their evidence, to the verifier model, so paraphrases are not marked unsupported.

## What it changes

* A **contradicted** claim caps the confidence at `CONF_CLAIM_CONTRADICTED_CAP` (0.35): the router escalates or
  sends the answer for review instead of returning it as confident.
* For answers of **two or more claims**, the grounding signal becomes the share of claims supported (partial counts
  half), if that is lower.
* The report travels with the answer: the dashboard's **Claims** panel (verdict, icon, source sentence and
  document per claim), `neuroroute.claims` in the API response, and the run log.
* `CONF_CLAIM_CHECK=false` switches it off.

## Measured

`scripts/claims_eval.py` builds 216 answers from the knowledge base. Half have one corrupted sentence: a changed
number, or a fact copied from another product's document with the name swapped. It compares claim-level checking
with whole-answer grounding at several thresholds. No model is involved, so the result is real, not simulated:
claim-level checking catches far more bad answers with no false alarms (table below). Caveat: the good answers copy their sentences word for word, which flatters word matching; real
answers paraphrase, which is what the LLM recheck is for.

On the simulated benchmark the claim check changes nothing: the simulated answers are short spans, and the
existing grounding signal already catches the wrong ones there. Its value is for longer answers from real models.

<!-- claims:start -->
216 answers built from the knowledge base (108 with one corrupted sentence, 108 without):

| Method | Bad answers caught | Good answers wrongly flagged |
|---|---|---|
| **Claim-level** (any claim contradicted or unsupported) | **85%** (wrong numbers 100%, borrowed facts 72%) | **0%** |
| Whole-answer grounding below 0.6 | 0% | 0% |
| Whole-answer grounding below 0.7 | 0% | 0% |
| Whole-answer grounding below 0.8 | 10% | 5% |
| Whole-answer grounding below 0.9 | 72% | 13% |

Every changed number was marked *contradicted* (100%), with the source sentence that says otherwise. No model is involved, so these numbers are real; but the good answers copy their sentences word for word, which flatters word matching. Real answers paraphrase, which is what the optional verifier-model recheck (`CONF_CLAIM_LLM=true`) is for.
<!-- claims:end -->
