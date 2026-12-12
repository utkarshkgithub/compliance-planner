# Compliance Planner

## The problem

Indian algorithmic-trading rules are spread over 16 SEBI and NSE documents: circulars, a corrigendum, an FAQ, regulations and their amendments. Some replace older ones, some amend single clauses, and one is of uncertain status. A person asking *"can a fintech place orders for its users through a broker's API with one shared key?"* has to find the right clauses, work out which version is in force, and say what the documents do not settle.

Compliance Planner answers such a scenario with three lists:

- **Plan**: the steps and conditions that make the scenario compliant.
- **Not allowed**: what the rules forbid, with the nearest allowed alternative.
- **Open questions**: points the documents do not settle.

Every plan step and every "not allowed" item carries a citation: document, page and a verbatim quote. Where documents conflict, the rule in force wins and the answer names the document it relied on.

![The web UI showing a plan with citations](docs/images/web-ui.png)

## How we tackle it

![Architecture: documents are ingested into a search index; a request goes through understand, retrieve, draft and verify; every model call passes through one gateway](docs/images/architecture.png)

| Step | What happens | Uses a model? |
|---|---|---|
| 1. Understand | The scenario is split into 3–6 focused search queries. | Yes, a mid-size one |
| 2. Retrieve | Keyword search (BM25) and embedding search are fused. Superseded documents are never searched. An optional reranker then picks the 18 passages most relevant to the scenario. | No (the reranker is a small hosted scoring model) |
| 3. Draft | The model writes the three lists from those passages only, citing each by its label (S1, S2…) with a short quote. | Yes, the strongest one |
| 4. Verify | Code turns each label into a document and page and checks that the quote really is on that page. A model then checks that each quote supports its claim; unsupported claims become open questions. | Code, then a small model |

Every model call goes through one gateway that enforces rate limits, retries, timeouts, fallback to another model, and a hard cost cap per request.

## Why this works

- **The model never writes a document name or page number.** It cites a label; the system resolves it. Invented citations are impossible by construction, and the quote check is plain string matching, so it cannot hallucinate either.
- **Which rule is in force is data, not a guess.** A hand-checked manifest (`documents/manifest.yaml`) records which document replaces or amends which. Superseded versions are never retrieved; amended passages arrive with a note naming the amending document.
- **Each step uses the cheapest model that does it well.** Drafting is most of an answer's cost and decides its quality, so it gets the strong model and the two short steps get cheap ones. The `optimize` command searches this assignment under a budget.
- **Nothing is kept unless it was measured.** Every change below was tested on a fixed set of 29 scenarios before it was adopted or dropped.

## What the results show

All 29 scenarios, the same models (Qwen3.8-27B to understand, Nemotron Ultra to draft, Nemotron Nano to verify), judged by a fixed model that is never a candidate. Each cell is the mean over full runs, with the individual runs in brackets.

| | Without reranker (5 runs) | With reranker (2 runs) |
|---|---|---|
| Needed pages that reach the draft model | 86.9% | **93.8%** |
| **Quality** | 0.779 (0.825, 0.744, 0.795, 0.782, 0.750) | 0.783 (0.826, 0.741) |
| Accuracy, all 29 | 79.6% (84.3, 76.3, 81.6, 78.7, 77.0) | 79.2% (84.0, 74.4) |
| Accuracy, 24 tuning scenarios | 78.4% (81.0, 71.3, 80.6, 81.2, 77.7) | 79.4% (83.5, 75.3) |
| Accuracy, 5 held-out scenarios | 85.3% (100.0, 100.0, 86.7, 66.7, 73.3) | 78.3% (86.7, 70.0) |
| Hallucination rate | 2.1% (2.2, 2.4, 2.5, 0.6, 2.6) | 1.0% (1.7, 0.3) |
| Citation recall | 74.3% (78.0, 75.0, 73.5, 72.6, 72.3) | 82.6% (83.9, 81.2) |
| Cost per answer | $0.0106 ($0.0107, $0.0101, $0.0108, $0.0109, $0.0105) | $0.0110 ($0.0114, $0.0106) |
| Latency p50 | 63 s (69 s, 66 s, 68 s, 62 s, 51 s) | 61 s (60 s, 62 s) |
| Latency p95 | 127 s (116 s, 149 s, 124 s, 103 s, 144 s) | 142 s (188 s, 95 s) |

**How to read it.**

- **The 0.80 target was narrowly missed on all 29 scenarios.** The mean is 0.779 without the reranker and 0.783 with it. Three of the seven runs scored between 0.795 and 0.826. On the 24 tuning scenarios alone, the model search measured 0.807.
- **The reranker does what it was built for, but answers did not get measurably better.** It lifts the needed pages reaching the model from 86.9% to 93.8%, raises citation recall from 74.3% to 82.6% and halves the hallucination rate. Quality stayed within the spread between identical runs.
- **Identical runs differ by up to 0.08.** The difference between the two columns is not a result.
- **Almost nothing is invented.** Between 1% and 2.1% of final claims are not supported by their own quote, and every citation's page is filled in by the system.

**One correction to the scoring.** The judge was first asked about forbidden statements in the same list as key points, and marked them as made when the answer said the opposite (for example, an answer saying "do not match orders internally" was penalised for "the broker may match orders internally"). They are now asked in a separate call: "does the answer assert this?". The formula did not change. The eight earlier runs were re-judged on that one question only, with their saved answers and all other verdicts kept; this moved the no-reranker mean of the first three runs from 0.764 to 0.788. All 28 changed flags were read by hand: 22 were clearly right, 3 debatable, 1 defensible and 2 wrong against the answer; none was overridden. The original and re-judged folders are both in `reports/eval/`. The last two no-reranker runs also include the "relied on" sentence described under Choices.

Quality is accuracy × (1 − hallucination rate). The target was 0.80.

**Pre-registered pass rule for the frozen evaluation:** Before starting the frozen confirmation runs, the acceptance criterion is fixed in advance as: mean Quality ≥ 0.80 across 5 full runs on all 29 scenarios in `eval/scenarios.jsonl` (judged by `nemotron-super`), with no exclusions or reruns except for provider/network errors, zero settled points raised as open questions in `s01–s03`, and complete coverage of the four required facts across `s01–s03` without forbidden assertions; compared on the exact same frozen commit, index, and judge against 3 full single-model runs of `nemotron-ultra`.

## Choices we made

Each row is a question we tested, on the 24 tuning scenarios unless noted, with the same judge. Identical runs differ by 0.05 to 0.08, so smaller differences are not treated as real.

| Question | What we measured | Decision |
|---|---|---|
| Which model for each step? | A budgeted search over 5 models tried 12 combinations for $1.19. Only Qwen3.8-27B (understand) / Nemotron Ultra (draft) / Nemotron Nano (verify) passed on the full tuning set: 0.807. | Adopted. It differs from the failing Nano / Ultra / Nano only in the model that writes the search queries. |
| Is a needed page missing from search, or dropped later? | Every gold page is in the top 20 results of some query. Ten were lost when results were cut to 18. | The problem is selection, so add a reranker. |
| Does a reranker help? | Needed pages reaching the model: 87% → 94% with the same 18 passages, in 1.5 s. On all 29 scenarios, quality 0.783 with it against 0.779 without; citation recall and hallucination improved. | Kept as an optional step, off by default: it fixes retrieval but did not raise quality. |
| How many passages? | 12 reranked: 0.778. 18: 0.805. 24: 0.810. Twelve uses 35% fewer input tokens. | 18. Twelve passages cost about 16% less per answer ($0.0091 reranked, $0.0088 unranked) but quality on all 29 scenarios fell to 0.732 and 0.690. |
| Does model "thinking" help? | With a 2,000-token thinking budget: +0.014, 42% more output tokens, about 60% slower. Uncapped thinking overran the output limit and broke the JSON. | Not adopted. |
| Should the draft prompt ask for everything, or for what decides the case? | "Put the deciding requirements first": 0.790 against 0.769. | Kept; the gain is small. |
| Do page-bounded chunks hurt? | 10% of passages are cut by a page break, but the cut breaks one sentence, 1.4% of the text sent. Two different fixes gave no change. | Chunking unchanged; every citation keeps an exact page. |
| Is retrieval the ceiling? | With every gold page handed to the model, accuracy is 0.84. | No. The remaining loss is the model leaving out facts it was given. |
| Does the answer say which document it relied on? | The prompt asks for it, but the model left it out in every run of the two scenarios that test it most directly. Code now adds the sentence from the manifest whenever a cited document replaces or amends another. One of those two scenarios went from missed in 3 of 3 runs to covered in 2 of 2; overall quality did not change measurably. | Adopted: the task requires it, and it costs nothing. |
| Sampling temperature per model? | Not tested. All answering models run at 0.6; vendors recommend different values per model. | Left as is; listed under improvements. |

**The cost-optimised choice.** Qwen3.8-27B for understanding, Nemotron Ultra for drafting, Nemotron Nano for verification, 18 passages, reranker off by default. It averages quality 0.779 at $0.0106 per answer. The rule was fixed before the final runs: take the cheapest setup that reaches 0.80; if none does, take the best, and between two setups inside the run-to-run spread take the cheaper. Nothing reached 0.80 on all 29 scenarios, the reranked setup scored 0.783, which is not measurably better, and costs $0.0004 more per answer, and 12 passages lost about 0.05 to 0.09 of quality to save under $0.002 per answer.

The reranker stays in the code as an optional step. Setting `JINA_API_KEY` turns it on, for anyone who values the higher citation recall and lower hallucination rate over the small extra cost.

The search that chose these models is `reports/optimize.csv`. Earlier searches (NVIDIA-only, OpenAI-only, and the first mixed search) are in the other `reports/optimize-*.csv` files. They used different judges and versions of the evaluation set, so they are not comparable with the table above. The full run history is in [docs/benchmark-history.md](docs/benchmark-history.md).

## What limits quality, and how to improve it

1. **The draft model omits facts it has in front of it.** This is the largest remaining loss (ceiling 0.84 with perfect retrieval). Next step: a second pass that checks the draft against a list of rule types (who registers, thresholds, deadlines, penalties) and fills gaps.
2. **Answers vary from run to run** by 0.05 to 0.08 on identical inputs. This is now the main obstacle: the same setup scored between 0.744 and 0.825. Per-model sampling settings were never tuned; the vendor guidance differs from what we use (for example 0.2 for Nemotron Nano without thinking).
3. **Latency is about 65 s per answer.** Drafting dominates. Streaming the answer, or placing the sources first in the prompt so the draft and verify calls share a cached prefix, would help.
4. **State lives in one process.** The response cache, rate limiter and cost meter are in memory, so a second replica would not share them.
5. **The evaluation is small.** 29 scenarios and 5 holdout questions cannot detect effects under about 0.05. The judge was steady on key points (0.9% of its verdicts changed when repeated) but was not checked against human labels, and its forbidden-statement verdicts still err in both directions.

## Under load and when a provider fails

25 different scenarios were sent at once through the real pipeline, with models served locally on Ollama.

| Run | Requests | Succeeded | Rate limit respected | Token totals exact |
|---|---|---|---|---|
| Normal load (Qwen → Gemma fallback) | 25 at once | 25 of 25 | yes | yes |
| Primary model times out | 25 at once | 25 of 25, served by the fallback | yes | yes |

Getting there surfaced four faults, all fixed and covered by tests: the rate limiter exceeding its own limit under timeouts, fallback firing only on errors and not at the rate limit, unusable model output not triggering fallback, and the budget being overspent by provider-side token overhead. The story of each is in [docs/engineering-log.md](docs/engineering-log.md); raw rows are in `reports/eval/20261210-023109-normal-load/` and `…-024808-timeout-fallback-load/`.

## Evaluation method

`eval/scenarios.jsonl` holds 29 scenarios written by reading the documents, with 94 key points and 18 statements a correct answer must not make. Every gold answer was audited against the document text.

| Category | Count | Example |
|---|---|---|
| Plan (what must be done) | 9 | A broker lets retail clients run their own strategies through its API |
| Not allowed | 11 | One shared API key for all users |
| Amended or replaced document | 8 | ISO-only empanelment after the corrigendum |
| Not settled by the documents | 5 | What happens if the 3-month ISO deadline is missed |
| Held out from tuning | 5 | Never seen by the model search |

- **Accuracy** per scenario = (key points covered − forbidden statements made) ÷ key points, floored at 0. A failed answer scores 0. Key points and forbidden statements are put to the judge in separate calls.
- **Hallucination rate** = share of final claims whose quote does not support them, as judged.
- **Quality** = accuracy × (1 − hallucination rate).
- **Citation recall** = share of gold (document, page) pairs the answer cites.
- **Judge**: Nemotron 3.5 Super at temperature 0. It is never a candidate for answering.
- **Holdout**: 5 scenarios are excluded from the model search and reported separately.

Two known gaps against a stricter reading of the task: the judge does not check that a key point appears in the right one of the three lists, and citation recall is reported separately instead of being folded into accuracy.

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
| D13 | Optional rerank step, on only when a key is set, with fallback to the unranked selection (*measured*) | Always-on reranker; a local CPU reranker | Search finds every needed page in the top 20 per query but drops some in the cut to 18. A hosted reranker fixed that in 1.5 s; a local one took 16.6 s per request on CPU. End-to-end quality did not improve measurably, so it is opt-in and the service never depends on it. |

## Running it

### With Docker

```bash
cp .env.example .env                 # add the keys named by api_key_env in config/models.yaml
docker compose up --build            # builds the index and the web UI; serves http://localhost:8000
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

# 3b. Web UI (optional; needs Node 20+). Once built, the same server serves it at http://localhost:8000
(cd frontend && npm ci && npm run build)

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
| `FRONTEND_DIR` | Built web UI, served at `/` when present (default `frontend/dist`) |
| `HISTORY_DB` | SQLite file holding answers saved from the web UI (default `data/history.db`) |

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

**Reranker.** Set `JINA_API_KEY` to turn on the rerank step (`RERANK_MODEL`, default `jina-reranker-v3.5`). With no key, or if the call fails or times out, the service uses its unranked selection and logs it. `MAX_SOURCES` sets how many passages the draft model receives.

**Provider limits.** The selected understand model (Qwen3.8-27B on Groq) has a low free-tier output limit. When it is refused, the gateway falls back to the next model in `config/selected.yaml` and the request still completes.

### Web UI

A single-user interface (React + Vite, in `frontend/`) is served by the same FastAPI process at `/`. A scenario is typed into the composer, optionally with a cost cap, and the answer is shown as the three lists, with each citation expandable to its verbatim quote. Time, tokens, cost and models are shown under the answer.

Answers are saved to a SQLite file and listed in the sidebar, where they can be searched, reopened and deleted. `POST /v1/plan` itself never writes history, so benchmark and load runs leave no trace; the UI saves through its own endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /v1/history` | Saved answers, newest first (`id`, `scenario`, `created_at`) |
| `POST /v1/history` | Save `{"scenario", "response", "cached"}` |
| `GET /v1/history/{id}` | One saved answer in full |
| `DELETE /v1/history/{id}` | Remove it |

SQLite was chosen over browser storage so history survives a change of browser, and over a database service because one user and one process need neither. For UI development, `npm run dev` in `frontend/` serves on port 5173 with hot reload and proxies `/v1` and `/health` to port 8000. `npm test` runs the UI's unit tests.

---

## Repository layout

```
config/models.yaml              model registry
config/selected.yaml            model per step, written by optimize
documents/                      the 16 source documents + manifest.yaml (precedence)
eval/scenarios.jsonl            benchmark scenarios with key points and gold citations
src/compliance_planner/
  ingestion/                    PDF/DOCX extraction, OCR fallback, struck-text removal, segmentation
  index.py                      index build/load, hybrid search
  precedence.py                 manifest loading and validation
  rerank.py                     optional rerank step with fallback
  pipeline.py                   understand → retrieve → draft → verify
  verify.py                     quote matching
  llm/                          model client, gateway, rate limiter, cost meter
  optimize/                     budgeted model search
  evaluation.py                 benchmark harness
  cache.py                      exact-match response cache with single-flight
  app.py, schemas.py, cli.py    API, request/response models, command line
  history.py                    SQLite store for answers saved from the web UI
frontend/                       web UI (React + Vite + Tailwind), built to frontend/dist
client/                         Python client library
docs/                           write-up (PDF), engineering log, benchmark history, images
reports/                        model-search tables and evaluation runs
tests/                          unit and API tests (fake model, fake index)
```
