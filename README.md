# Compliance Planner

Compliance Planner answers business questions about Indian algorithmic-trading rules. Given a scenario, such as *"a fintech wants to place orders for its users through a broker's API with one shared key"*, it returns three lists, each grounded in 16 SEBI and NSE documents:

- **Plan**: the steps and conditions that make the scenario compliant.
- **Not allowed**: anything the rules forbid, with the nearest allowed alternative.
- **Open questions**: points the documents do not settle.

Every plan step and every "not allowed" item carries citations (document, page, verbatim quote). Where documents conflict, the rule currently in force wins, and the answer names the document it relied on.

The project is built incrementally. Each change is measured against a fixed benchmark before it is kept. This README is the running record of what exists, why it was built that way, and what the numbers say.

> Engineering exercise, not legal advice.

---

## Progress

| Area | State | Notes |
|---|---|---|
| Document ingestion (PDF, DOCX, OCR, struck-through text) | Done | Page-accurate text; OCR only for image-only regions |
| Precedence of documents (in force / amended / superseded) | Done | Hand-verified `documents/manifest.yaml` |
| Hybrid retrieval (BM25 + embeddings) | Done | Local, in-memory |
| Pipeline: decompose → retrieve → plan → verify | Done | Verify = code quote check + one LLM support check per answer |
| Footnote handling (prior wording of amended clauses) | Done | Layout-based, replaces a regex; see D10 |
| Response cache for repeated scenarios | Done | Exact match, config-fingerprinted, single-flight; see D11 |
| `POST /v1/plan` with spec'd JSON and error envelope | Done | |
| Evaluation set (29 scenarios, 5 held out) and benchmark harness | Done | See [Benchmarks](#benchmarks) |
| Clause-aware chunking | **Next, decision pending** | Current chunker is measurably weak; see [Open decisions](#open-decisions) |
| Model gateway: per-model rate limits, retries, fallback chains (on error, rate limit and timeout), request deadline, strict budget caps | Done | Every pipeline call goes through it; load- and failure-tested with real models (see [Parallel load and provider failure](#parallel-load-and-provider-failure)) |
| Several models from different hosts | Done | Self-hosted `qwen3:8b` plus two hosted OpenAI-compatible endpoints (Qwen3.5-9B, Gemma-4-E4B) |
| Per-step model selection (`optimize`) | Done | Budgeted search over step combinations writes `config/selected.yaml` and `reports/optimize.csv` |
| Python client library | Done | `pip install ./client`; sync and async (`compliance_planner_client`), typed models/exceptions, retries |
| Docker | Done | `docker compose up --build` builds the index into the image and serves the API; verified with and without API keys |

---

## How it works

```
documents/ ──ingest──► data/index/  (chunks.jsonl + embeddings.npy)
documents/manifest.yaml  (which document is in force, which amends which)

POST /v1/plan
  1. decompose  (LLM)   scenario → 3–6 search queries
  2. retrieve   (local) BM25 + cosine, fused by reciprocal rank; superseded documents excluded;
                        passages from amending documents pulled in next to the passages they amend
  3. plan       (LLM)   JSON plan / not_allowed / open_questions, citing sources by label (S1, S2…)
  4. verify     (code)  label → document + page resolved by the system; quote must appear in the
                        cited passage; claims left without a valid citation are removed
```

**Why these stages.**

- **Decompose.** A scenario usually involves several actors and activities, for example a research analyst, a black-box algo and several brokers. A single query against the whole scenario reliably misses some of the rules. Splitting it into focused queries is cheap and widens recall.
- **Retrieve.** Retrieval uses no LLM, so it is deterministic, free and fast. Two signals are combined because they fail differently: keyword search finds exact terms ("static IP", "10 OPS"), while embeddings find paraphrases ("hidden strategy logic" → "black box").
- **Plan.** The model never writes a document name or a page number. It cites a source label, and the system maps the label back to the document and page. This removes invented filenames and page numbers by construction.
- **Verify.** Verification is plain string matching, so it cannot itself hallucinate. A quote is accepted if it appears in the cited passage, either exactly or with small PDF-extraction noise. The text returned to the user is always copied from the document, never from the model.

**Precedence is data, not inference.** The corpus is fixed and small (16 files). Who supersedes or amends whom is recorded once in `documents/manifest.yaml`, checked against each document's own wording ("replaces", "shall stand revised", the FAQ disclaimer), and covered by tests.

The alternative was an earlier heuristic module, about 300 lines of regex over cover pages. It was removed. A single wrong guess there silently hides a rule that is in force, and the guesses could not be audited.

Superseded versions (10 → 11, 13 → 14) are never retrieved. Amended documents carry a note in the prompt naming the amending document and saying that it prevails.

---

## Design decisions

Each decision records the options considered and the reason for the choice. Decisions marked *measured* were taken from benchmark numbers.

| # | Decision | Alternatives considered | Reason |
|---|---|---|---|
| D1 | Precedence in a hand-checked manifest | Regex heuristics; LLM extraction at ingest | Exact and auditable for a fixed 16-document corpus; trivial to change. LLM extraction is the path if the corpus becomes open-ended. |
| D2 | Local index (`chunks.jsonl` + `embeddings.npy`, numpy + BM25) | Neo4j graph; SQLite FTS5 + sqlite-vec | About 2k chunks fit in memory, and search takes milliseconds. A database service added operational weight without adding retrieval quality. |
| D3 | Local CPU embeddings (`BAAI/bge-base-en-v1.5`, fastembed) | Hosted embedding API | Query-time search does not depend on any external service, and there is no per-query cost. |
| D4 | Citations by source label; verbatim-quote check in code | Trust model-written citations; LLM-only verification | Removes invented pages and filenames by construction, and gives a deterministic hallucination signal. |
| D5 | Async from the first version (FastAPI + one shared `httpx.AsyncClient`) | Sync first, async later | Serving 25 parallel requests is a requirement, and converting sync code to async later amounts to a rewrite. |
| D6 | JSON through prompt + Pydantic validation + one repair retry | Provider-specific structured-output modes | Portable across OpenAI-compatible and Anthropic APIs, including small local models. |
| D7 | Benchmark before tuning | Tune by inspection | Changes to chunking, prompts or models are kept only if the numbers improve. |
| D8 | Sampling settings per model in config (`sampling: {temperature, top_p, seed}`), Qwen3 at 0.6 / 0.95 | Global temperature 0 | Qwen documents that greedy decoding degrades its thinking mode and can cause endless repetition. Each provider has different recommended values, so they live with the model entry; a fixed seed keeps sampled runs comparable. |
| D9 | Document 16 marked `uncertain`: citable, flagged in the prompt, never prevails, ranked last | Treat as in force; exclude it | Its status could not be confirmed from the corpus. Excluding it loses content no other document has; trusting it fully risks citing a rule that is no longer current. |
| D10 | Footnotes removed by page layout (*measured*) | Regex on footnote wording ("Prior to its substitution … read as under") | The regex only knew one document's phrasing. Layout (smaller-than-body font in the lower part of the page) is document-independent. Measured: old-wording markers 42 → 0, page-furniture lines 342 → 84, source recall unchanged at 91.7%. |
| D11 | Exact-match response cache keyed on normalized scenario + config fingerprint, with single-flight | Semantic (embedding-similarity) cache; no cache | Compliance answers must not be reused for a merely *similar* question. The fingerprint covers prompts, models, sampling, retrieval constants, index and manifest, so any change invalidates old answers. Single-flight makes 25 identical concurrent requests cost one pipeline run. Failures are never cached. |
| D12 | Gateway: reserve-then-settle cost meter, exact 60 s sliding-window limits, retry with backoff then fall back along a per-step chain | Token bucket; check budget after each call | "Never overspend" only holds if cost is reserved *before* a call at its worst case. A token bucket admits a burst plus refill, up to twice the limit in one minute; a sliding window cannot. |

---

## Benchmarks

### Evaluation set

`eval/scenarios.jsonl` holds 23 scenarios, written by reading the documents directly. Every gold page reference was checked against the extracted page text.

| Category | Count | Example |
|---|---|---|
| Plan (what must be done) | 7 | Broker lets retail clients run their own Python strategies via API |
| Not allowed | 10 | One shared API key for all users; matching API clients' orders internally |
| Amended / replaced document | 6 | Call recordings for institutional clients (RA Regulations 2026 vs. 2025); ISO-only empanelment after the corrigendum; market orders (2026 NNF circular replaces 2025) |
| Not settled by the documents | 4 | Consequence of missing the 3-month ISO deadline; copy-trading; empanelment fee |

Each scenario lists the key points a correct answer must contain, the section each point belongs in, and the gold citations (document plus acceptable pages). The categories overlap, which is why the counts sum to more than 23.

### Metrics and how they are measured

| Metric | Definition |
|---|---|
| **Source recall** (retrieval) | Share of gold citations whose (document, page) appears among the passages given to the model. Decomposition queries are cached, so retrieval variants are compared on identical queries without any generation calls. |
| **Accuracy** | Mean share of key points the answer states, as graded by an LLM judge against a fixed rubric (same meaning counts; vague or partial does not). |
| **Hallucination rate** | Share of claims in the **final** answer whose quoted text does not support the claim, as graded by the judge. Quotes that do not exist in the source are removed before this point, so this measures what a user actually sees. |
| **Pre-verification unsupported rate** | The same share measured on the model's draft, before code verification. The gap between this rate and the hallucination rate is what the verifier removes. |
| **Citation recall** | Share of gold (document, page) pairs that the final answer cites. |
| **Not-allowed / open-question detection** | Whether the answer has at least one item in the expected section, on the scenarios that require one. |
| **Cost per answer, latency** | From the `usage` block of each response; latency is end-to-end p50 and p95. |

The judge is the same model as the system under test (`qwen3:8b`), so absolute scores carry self-grading bias. Comparisons between runs remain valid because the judge is held fixed.

### Results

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

### Parallel load and provider failure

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

### Larger drafting model

Does a larger drafting model raise accuracy? Both runs use Nemotron 3.5 Lightning (30B, 3B active) for decompose and verify, all 29 scenarios, and Nemotron 3.5 Super as judge; only the plan model changes. Configs: `config/experiments/lightning-all-steps.yaml` and `config/experiments/ultra-draft.yaml` (they reference a `nemotron-lightning` entry; add it to `models.yaml` to re-run them).

| Run | Quality | Accuracy | Holdout accuracy | Hallucination | Unsupported before verification | Citation recall | Forbidden statements | Failed | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|
| Lightning drafts | 0.61 | 62.5% | 60.0% | 2.0% | 20.7% | 69.4% | 4 | 1 (s17: no valid JSON) | 27 / 58 s |
| Nemotron 3 Ultra (550B) drafts | **0.78** | **78.6%** | **83.3%** | **0.3%** | 7.7% | 79.3% | 2 | 1 (s13) | 116 / 200 s |

The drafting model was the largest single lever measured: +16 points of accuracy, holdout included, and the share of draft claims the verifier had to reject fell from 21% to 8%. The cost is latency. These runs use a different judge and models from runs 1–3 and are not comparable with them. An earlier attempt on qwen3:8b could not finish; it exposed two harness defects, both fixed: one unreadable judge reply, or one scenario hitting the 300 s request deadline, ended the whole run. Failed scenarios are now scored 0 and listed under `failed`, and `eval --resume` continues a stopped run.

Raw rows: `reports/eval/20261210-135607-nv-baseline-lightning/`, `reports/eval/20261210-215343-nv-draft-ultra/`.

### Model search (`optimize`)

`optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` over the five candidates in `config/models.yaml` (the judge, Nemotron 3.5 Super, is excluded from the candidates). Candidates are sorted by blended price; the search starts with the cheapest model on every step, binary-searches the draft model upward, then upgrades decompose and verify one step at a time. Holdout scenarios are never used in the search: each candidate is screened on 6 of the 24 tuning scenarios, and only the best are run on all 24. Only a pass on all 24 counts as meeting the bar. The figures below come from an earlier search that confirmed on all 29; they are replaced when the current search finishes. Every call, judge calls included, is reserved against the search budget before it is made.

| Stage | Understand | Draft | Verify | Quality | Hallucination | $ / answer | p50 / p95 |
|---|---|---|---|---|---|---|---|
| pilot (6) | Nemotron Nano | Nemotron Nano | Nemotron Nano | 0.50 | 9.4% | 0.0010 | 27 / 41 s |
| pilot (6) | Nemotron Nano | gpt-oss-120b | Nemotron Nano | 0.35 | 3.7% | 0.0046 | 107 / 134 s |
| pilot (6) | gpt-oss-120b | Nemotron Ultra | Nemotron Nano | 0.66 | 0.0% | 0.0120 | 65 / 105 s |
| pilot (6) | Nemotron Nano | Nemotron Ultra | Nemotron Nano | 0.80 | 1.6% | 0.0110 | 46 / 89 s |
| **full (29)** | **Nemotron Nano** | **Nemotron Ultra** | **Nemotron Nano** | **0.85** | **0.0%** | **0.0102** | **46 / 92 s** |

13 combinations were tried for $1.02 of the $5 budget; the full table is `reports/optimize.csv` and the choice is `config/selected.yaml`. Drafting is about 91% of the cost of an answer, so the cheap model keeps the short structured steps. Against Nemotron Ultra on every step ($0.0124 per answer, quality 0.72, from an earlier search over a different model set with the same prices, `reports/optimize-nvidia-only.csv`), the selection costs 17% less at higher quality. That earlier search spent $4.69 and found no combination at 0.80 (best 0.77); it is kept as an example of the search reporting a miss honestly.

If `config/models.yaml` is replaced by another model set, `selected.yaml` no longer matches it: the service logs a warning and uses the configured models until `optimize` is re-run.

The engineering log, `docs/engineering-log.md`, records each failure along the way and how it was resolved.

---

## Open decisions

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

---

## Running it

### With Docker

```bash
cp .env.example .env                 # add the keys named by api_key_env in config/models.yaml
docker compose up --build            # builds the index at image build; serves http://localhost:8000
curl -s localhost:8000/health
curl -s localhost:8000/v1/plan -H 'Content-Type: application/json' \
  -d '{"scenario": "A fintech app wants to place orders for users via a broker API using one shared key."}'

# Optimize and evaluate inside the container (config/ and reports/ are mounted from the host)
docker compose run --rm api python -m compliance_planner.cli optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run --rm api python -m compliance_planner.cli eval --label my-run
```

`config/models.yaml` is mounted into the container, so editing it (or re-running `optimize`) takes effect on the next start without a rebuild. The service starts without any key; a request then fails with an error naming the missing variable.

### Without Docker

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), `tesseract-ocr` (optional; used for text that exists only as images), and any OpenAI-compatible or Anthropic chat model.

```bash
uv sync
cp .env.example .env                           # keys, cost cap, paths

# 1. Build the index (extraction + OCR + embeddings; CPU-heavy, run once)
uv run python -m compliance_planner.cli ingest

# 2. Ask from the command line
uv run python -m compliance_planner.cli ask "A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key." --show-sources

# 3. Serve the API
uv run uvicorn compliance_planner.app:app --port 8000
curl -s localhost:8000/v1/plan -H 'Content-Type: application/json' \
  -d '{"scenario": "A broker wants to host its API order-routing server in Singapore."}'

# 4. Optimize per-step models under a budget
uv run python -m compliance_planner.cli optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 5. Benchmark
uv run python -m compliance_planner.cli eval --retrieval-only    # minutes, retrieval only
uv run python -m compliance_planner.cli eval --label my-run      # full end-to-end, judged
uv run python -m compliance_planner.cli eval --ids s03,s09       # a subset
uv run python -m compliance_planner.cli judge-sample --report reports/eval/<run>   # 20 verdicts to check by hand
uv run python -m compliance_planner.cli judge-agreement                             # after filling labels.csv

# 6. Tests (no model or network needed)
uv run pytest
```

Benchmark reports are written to `reports/eval/<timestamp>-<label>/` (`summary.json` plus per-scenario rows with the full answers).

### Configuration

**Models.** Models are listed in `config/models.yaml`, and adding or swapping one is a config change only:

```yaml
models:
  - id: qwen3-8b-local
    api: openai                      # openai | anthropic
    base_url: http://localhost:11434/v1
    api_key_env: ""                  # env var holding the key ("" for none)
    model: qwen3:8b
    price_per_million_tokens: {input: 0.0, output: 0.0}
    limits: {requests_per_minute: 30, tokens_per_minute: 200000}
    timeout_s: 300                   # optional
    headers_env: {}                  # optional extra headers read from env vars
    sampling: {temperature: 0.6, top_p: 0.95, seed: 42}   # optional; unset values are not sent
```

The first model is used for every step unless `MODEL_ID` is set. `JUDGE_MODEL_ID` (or `--judge`) names the model that scores answers in `eval` and `optimize`. It is required, so every reported number has a known, fixed judge; `optimize` never uses it as a candidate and records it in `selected.yaml`. To point at a different file, set `MODELS_CONFIG`.

**Environment variables.** These are listed in `.env.example`:

| Variable | Purpose |
|---|---|
| `DOCUMENTS_DIR` | Location of the documents |
| `INDEX_DIR` | Location of the built index |
| `MODELS_CONFIG`, `MODEL_ID`, `JUDGE_MODEL_ID` | Model selection |
| `EMBEDDING_MODEL` | Embedding model for the index and queries |
| `DEFAULT_MAX_COST_USD` | Per-request cost cap when a request does not set one |

### API

`POST /v1/plan` takes `{"scenario": str, "max_cost_usd": float?}` and returns `plan`, `not_allowed`, `open_questions` and `usage`, exactly as specified. Errors use `{"error": {"type", "message"}}`:

| Status | `type` | When |
|---|---|---|
| 422 | `invalid_request` | Bad input |
| 402 | `budget_exceeded` | The request cost cap was reached |
| 429 | `rate_limited` | The provider rate-limited the call |
| 502 | `upstream_error`, `upstream_rejected`, `model_output_invalid` | Provider failure, rejected request, or unusable model output after one repair attempt |
| 504 | `upstream_timeout` | The provider timed out |
| 500 | `internal_error` | Unexpected error |

---

## Repository layout

```
config/models.yaml              model registry
documents/                      the 16 source documents + manifest.yaml (precedence)
eval/scenarios.jsonl            benchmark scenarios with key points and gold citations
src/compliance_planner/
  ingestion/                    PDF/DOCX extraction, OCR fallback, struck-text removal, segmentation
  index.py                      index build/load, hybrid search
  precedence.py                 manifest loading and validation
  pipeline.py                   decompose → retrieve → plan → verify
  verify.py                     quote matching
  llm/                          OpenAI-compatible + Anthropic client, typed errors, cost
  evaluation.py                 benchmark harness
  app.py, schemas.py, cli.py    API, request/response models, command line
tests/                          unit and API tests (fake model, fake index)
```
