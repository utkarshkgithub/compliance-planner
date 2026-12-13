# Benchmark history

Earlier runs, kept as they were written. They used different models, judges and versions of the
evaluation set, so numbers here are not comparable with each other or with the current results in
the README. The chunking question at the end was later answered by measurement; see "Choices we
made" in the README.

## Results

**Run 1: baseline** (2026-12-10). One model (`qwen3:8b`, Q4, Ollama on an NVIDIA A100) for every step and as judge, sampled at temperature 0.6 / top_p 0.95 with a fixed seed. Page-bounded regex chunker, 2,153 chunks, 18 sources per request.

| Metric | Value |
|---|---|
| Source recall | 91.7% (18 of 22 scenarios at full recall) |
| Accuracy (key points covered) | 66.5% |
| Hallucination rate (final answer) | 27.7% (18 of 65 claims) |
| Pre-verification unsupported rate | 44.7% (the code check dropped 20 of 85 draft claims) |
| Citation recall | 62.5% |
| Not-allowed detection | 90% |
| Open-question detection | 100% |
| Cost per answer | $0 (self-hosted; GPU time not priced in `models.yaml`) |
| Tokens per answer | 6.8k input / 1.9k output |
| Stale (superseded) citations | 0 |
| Latency p50 / p95 | 20.1 s / 37.3 s |

**Reading the baseline.**
- **Generation, not retrieval, is the main source of error.** Retrieval places 92% of the gold pages in front of the model, yet only two-thirds of key points reach the answer. Of the 11 scenarios scoring below 60%, 8 had every gold page retrieved. Typical misses are the specific, decisive facts (empanelment as an algo provider, the 1 April 2026 applicability date, the penalty amounts), not whole topics.
- **The code verifier is doing real work.** It removed 20 of 85 draft claims whose quotes do not exist in the cited source. Of the claims that survive, the judge still rates 28% as not supported by their quote. That points to a missing semantic support check inside the pipeline.
- **Precedence holds.** No answer cites a superseded document. Decisions in the scenarios are mostly put in the right section: 90% not-allowed detection, 100% open-question detection.
- **Caveat.** The judge is the model under test. A manual spot check of its verdicts is pending, so these absolute numbers are provisional; comparisons between runs remain valid.
- Raw rows: `reports/eval/20261210-003557-baseline/`.

**Runs 2 and 3: verifier fixes and an LLM support check.** Accuracy now subtracts forbidden statements (`must_not_include`), and quality = accuracy × (1 − hallucination rate). Five scenarios are held out from tuning.

| Metric | Baseline | Run 2: verifier fixes + strict support check | Run 3: softer support prompt |
|---|---|---|---|
| Quality | 0.481 | **0.504** | 0.475 |
| Accuracy | 66.5% | 54.9% | 55.0% |
| Accuracy, holdout (5) | n/a | 80.0% | 66.7% |
| Hallucination rate | 27.7% | **8.2%** | 13.6% |
| Claims moved to open questions | n/a | 30 | 28 |
| Forbidden statements made | n/a | 0 | 1 |
| Citation recall | 62.5% | 54.5% | 60.6% |
| Not-allowed detection | 90% | 80% | 100% |
| Latency p50 / p95 | 20.1 / 37.3 s | 27.4 / 37.3 s | 27.6 / 34.7 s |

- **Run 2** cut the hallucination rate from 28% to 8%. Unsupported claims are now moved to open questions instead of shown. Accuracy fell because the model often paraphrases inside its "quotes" (s01 lost all six steps this way, correctly), and the strict prompt also moved some correct claims.
- **Run 3** softened the support prompt to recover those claims. Accuracy did not move (55.0%), while hallucinations rose to 13.6% and one forbidden statement got through. **Run 3 was reverted; the run 2 prompt stays.** The remaining accuracy gap is in generation (quoting verbatim, completeness), not in how strictly claims are checked.
- **Layout footnotes, end to end** (s05, s15, s16, s22, the scenarios touching amended clauses): mean accuracy 0.58 → 0.63, no stale citations either way. Four sampled scenarios cannot separate this from noise; the decision rests on the extraction measurements in D10.
- Raw rows: `reports/eval/20261210-012522-run2-verify-fixes/`, `…-014313-run3-support-prompt/`, `…-020111-layout-footnotes-e2e/`, `…-014955-layout-footnotes-retrieval/`.

**Response cache** (`cache-bench`, real pipeline runs on `qwen3:8b`): 5 scenarios asked twice, then 25 identical requests sent at once.

| | Requests | Model calls | Latency p50 |
|---|---|---|---|
| First ask | 5 | 15 | 24.0 s |
| Repeat ask | 5 (5 cache hits) | 0 | < 1 ms |
| 25 identical concurrent requests | 25 | 3 (one pipeline run, 24 coalesced) | 36.5 s wall |

Raw rows: `reports/eval/20261210-021630-qwen3-8b-cache/`.

## Parallel load and provider failure

`load-bench` fires 25 different scenarios at once through the real pipeline and gateway, and checks the gateway's own call log: the busiest 60-second window per model against its request limit, and the cost meter's token totals against the sum of every recorded call.

| Run | Chain | Result | Rate limit (busiest 60 s / limit) | Calls served by fallback | Token totals exact |
|---|---|---|---|---|---|
| Normal load | Qwen3.5-9B → Gemma-4-E4B | 25 / 25 | 60 / 60 | 64 (primary returned unusable JSON) | yes |
| Primary times out (5 s client timeout on `qwen3:8b`) | qwen3:8b → Gemma-4-E4B | 25 / 25 | 30 / 30 | 72 (219 timeouts on the primary) | yes |

What the first attempts showed, and what changed:

1. **A model that answers with unusable output did not trigger fallback.** Qwen3.5-9B is a reasoning model; with the decompose step's 1,024-token cap it spent the whole budget thinking and returned empty content. All 25 requests failed although a working fallback was configured. Now, when a model's output is still invalid after the one repair attempt, the step moves on to the next model in its chain.
2. **The fallback model was cold.** The hosted endpoint had scaled to zero and answered `503 no upstreams available` during its ~3-minute start, faster than the retry backoff could wait out. Retries are now configurable (`MAX_RETRIES`, `RETRY_MAX_DELAY_S`); the run was repeated with both endpoints warm. Keeping a fallback warm is an operational decision, noted for the deployment.
3. **The request limit was broken under failure: 55 calls in 60 s against a limit of 30.** The limiter took a request slot, then queued for tokens; when timed-out calls returned their tokens, the queued calls started together. Requests and tokens are now admitted together at one instant. A replay of the same load pattern at 200× speed is a unit test: 55 on the old limiter, 30 on the new one.

**Fallback on rate limit** (guide 4.3: fall back on error, rate limit *or* timeout). Until this change, a call whose model was at its own rate limit waited in line for that model; fallback only happened after failures. Now a model whose limit would make the call wait more than `RATE_LIMIT_MAX_WAIT_S` (5 s) passes it to the next model in the chain, and a request that no model can serve before `REQUEST_TIMEOUT_S` (300 s) fails at once with 429 `rate_limited`, without calling any provider. Measured with 40 parallel requests on two hosted models (Nemotron 3.5 Lightning → Nemotron 3.5 Bolt, 20 requests/min each); "before" is the same code forced to always wait:

| 40 parallel requests | Before: wait for the primary | After: fall back at the limit |
|---|---|---|
| Succeeded | 40 / 40 | 40 / 40 |
| Wall time | 580 s | 206 s |
| Latency p50 / p95 | 482 s / 559 s | 128 s / 197 s |
| Calls served by the fallback | 15 | 66 (29 diverted at the primary's limit) |
| Busiest 60 s per model / limit | 20/20, 9/20 | 20/20, 20/20 |
| 429s returned by the provider | 76 | 20 |
| Token totals exact | yes | yes |

The provider still returned 429s although our client never sent more than 20 requests in a minute, so its real limit for this model is below the 20 configured. The configured limit should match the provider's; the gateway's retry and fallback absorbed the difference here. Raw rows: `reports/eval/20261210-102754-rl-before-load/`, `reports/eval/20261210-103845-rl-after-load/`.

Reasoning models also needed one config option: Nemotron Lightning spent its whole 1,024-token decompose budget on hidden thinking and returned empty content. Models now take an optional `extra_body` in `models.yaml`, sent as-is to the provider (here `chat_template_kwargs: {enable_thinking: false}`): decompose then took 102 tokens and 1.4 s.

Latency in these runs (p50 ~3–8 minutes) is dominated by deliberately low request limits and by the forced timeouts, not by the models. Cost: both hosted endpoints are billed per GPU-second (H100 and A100-40GB); together they cost $3.39 for about 40 minutes up, including idle time and cold starts, according to the provider's billing report. Their per-token price in `models.yaml` is therefore 0, like the self-hosted model.

Raw rows: `reports/eval/20261210-023109-normal-load/`, `reports/eval/20261210-024808-timeout-fallback-load/`; the failing first attempts are kept in `…-022356-normal-load/`, `…-022759-normal-load/` and `…-023508-timeout-fallback-load/`.

## Larger drafting model

Does a larger drafting model raise accuracy? Both runs use Nemotron 3.5 Lightning (30B, 3B active) for decompose and verify, all 29 scenarios, and Nemotron 3.5 Super as judge; only the plan model changes. Configs: `config/experiments/lightning-all-steps.yaml` and `config/experiments/ultra-draft.yaml` (they reference a `nemotron-lightning` entry; add it to `models.yaml` to re-run them).

| Run | Quality | Accuracy | Holdout accuracy | Hallucination | Unsupported before verification | Citation recall | Forbidden statements | Failed | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|
| Lightning drafts | 0.61 | 62.5% | 60.0% | 2.0% | 20.7% | 69.4% | 4 | 1 (s17: no valid JSON) | 27 / 58 s |
| Nemotron 3 Ultra (550B) drafts | **0.78** | **78.6%** | **83.3%** | **0.3%** | 7.7% | 79.3% | 2 | 1 (s13) | 116 / 200 s |

The drafting model was the largest single lever measured: +16 points of accuracy, holdout included, and the share of draft claims the verifier had to reject fell from 21% to 8%. The cost is latency. These runs use a different judge and models from runs 1–3 and are not comparable with them. An earlier attempt on qwen3:8b could not finish; it exposed two harness defects, both fixed: one unreadable judge reply, or one scenario hitting the 300 s request deadline, ended the whole run. Failed scenarios are now scored 0 and listed under `failed`, and `eval --resume` continues a stopped run.

Raw rows: `reports/eval/20261210-135607-nv-baseline-lightning/`, `reports/eval/20261210-215343-nv-draft-ultra/`.

## Model search (`optimize`)

`optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` over the five candidates in `config/models.yaml` (the judge, Nemotron 3.5 Super, is excluded from the candidates). Candidates are sorted by blended price; the search starts with the cheapest model on every step, binary-searches the draft model upward, then upgrades decompose and verify one step at a time. Holdout scenarios are never used in the search: each candidate is screened on 6 of the 24 tuning scenarios, and only the best are run on all 24. Only a pass on all 24 counts as meeting the bar. The figures below come from an earlier search that confirmed on all 29; they are replaced when the current search finishes. Every call, judge calls included, is reserved against the search budget before it is made.

| Stage | Understand | Draft | Verify | Quality | Hallucination | $ / answer | p50 / p95 |
|---|---|---|---|---|---|---|---|
| pilot (6) | Nemotron Nano | Nemotron Nano | Nemotron Nano | 0.50 | 9.4% | 0.0010 | 27 / 41 s |
| pilot (6) | Nemotron Nano | gpt-oss-120b | Nemotron Nano | 0.35 | 3.7% | 0.0046 | 107 / 134 s |
| pilot (6) | gpt-oss-120b | Nemotron Ultra | Nemotron Nano | 0.66 | 0.0% | 0.0120 | 65 / 105 s |
| pilot (6) | Nemotron Nano | Nemotron Ultra | Nemotron Nano | 0.80 | 1.6% | 0.0110 | 46 / 89 s |
| **full (29)** | **Nemotron Nano** | **Nemotron Ultra** | **Nemotron Nano** | **0.85** | **0.0%** | **0.0102** | **46 / 92 s** |

13 combinations were tried for $1.02 of the $5 budget; the full table is `reports/optimize-first-search.csv` and the choice at the time was written to `config/selected.yaml`. Drafting is about 91% of the cost of an answer, so the cheap model keeps the short structured steps. Against Nemotron Ultra on every step ($0.0124 per answer, quality 0.72, from an earlier search over a different model set with the same prices, `reports/optimize-nvidia-only.csv`), the selection costs 17% less at higher quality. That earlier search spent $4.69 and found no combination at 0.80 (best 0.77); it is kept as an example of the search reporting a miss honestly.

If `config/models.yaml` is replaced by another model set, `selected.yaml` no longer matches it: the service logs a warning and uses the configured models until `optimize` is re-run.

The engineering log, `docs/engineering-log.md`, records each failure along the way and how it was resolved.

---

## Chunking: the question as it stood

**Chunking strategy.** The current chunker splits each page separately, at every numbered line. Measured on the built index:

- 22% of chunks are under 200 characters, for example `"2.4.5.1.2. TWAP 2.4.5.1.3. VWAP"`. They carry no meaning on their own, yet each one takes a source slot.
- About 500 chunks end at a page break in the middle of a sentence, so a rule that continues onto the next page is split in two.
- 624 chunks carry no section heading, and page furniture ("Page 24 of 38") appears as standalone chunks.
- 48 chunks exceed the size cap, and some tables are included twice.

In the baseline, every request fills all 18 source slots, and the misses on s02, s11, s18 and s21 are passages that were crowded out.

The proposed replacement:

- Chunk each document as a whole, with a map back to page numbers.
- Split at clause boundaries, merge small sibling clauses, and split oversized ones at sentence boundaries.
- Prefix each chunk with its heading path, for search only.
- Take the cited page from where the quote actually falls.

It will be kept only if source recall and accuracy improve on this benchmark.

## Scoring correction: forbidden statements asked separately

The judge was first asked about forbidden statements in the same list as key points, and marked them as made when the answer said the opposite (for example, an answer saying "do not match orders internally" was penalised for "the broker may match orders internally"). They are now asked in a separate call: "does the answer assert this?". The formula did not change. The eight earlier runs were re-judged on that one question only, with their saved answers and all other verdicts kept; this moved the no-reranker mean of the first three runs from 0.764 to 0.788. All 28 changed flags were read by hand: 22 were clearly right, 3 debatable, 1 defensible and 2 wrong against the answer; none was overridden. The original and re-judged folders are both in `reports/eval/`. The last two no-reranker runs also include the "relied on" sentence described under Choices.
