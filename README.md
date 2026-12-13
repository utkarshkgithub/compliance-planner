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
| 1. Understand | The scenario is split into up to 6 focused search queries. | Yes, a mid-size one (Qwen3.8-27B) |
| 2. Retrieve | Keyword search (BM25) and embedding search run for every query; each passage is searched together with the titles of the clauses above it. The top 80 hits of each query are fused, and the best passages are kept up to 24,000 characters (about 33). Superseded documents are never searched. | No |
| 3. Draft | The model writes the three lists from those passages only, citing each by its label (S1, S2…) with a short quote. | Yes, the strongest one (Nemotron Ultra) |
| 4. Verify | Code turns each label into a document and page and checks that the quote really is on that page. A model then checks that each quote supports its claim; unsupported claims are removed. Each open question is searched again and settled only if a passage that names its subject answers it. Code checks that "registered or empanelled with X" matches the party the cited page names. A last call keeps only open questions the documents leave unanswered. | Code, then the strongest model |

Every model call goes through one gateway that enforces rate limits, retries, timeouts, fallback to another model, and a hard cost cap per request.

## Why this works

- **The model never writes a document name or page number.** It cites a label; the system resolves it. Invented citations are impossible by construction, and the quote check is plain string matching, so it cannot hallucinate either.
- **Which rule is in force is data, not a guess.** A hand-checked manifest (`documents/manifest.yaml`) records which document replaces or amends which. Superseded versions are never retrieved; amended passages arrive with a note naming the amending document.
- **Strong models only where they pay for themselves.** Drafting is most of an answer's cost and decides its quality, so it gets the strongest model. The claim check also runs on it: a cheaper checker saved 17% but let wrong-party claims through. Writing search queries is a short task for a mid-size model. The `optimize` command searches this assignment under a budget.
- **Nothing is kept unless it was measured.** Every change below was tested on a fixed set of 29 scenarios before it was adopted or dropped.

## What the results show

All 29 scenarios, the same index, the same judge (Nemotron Super, never a candidate), commit-stamped runs in `reports/eval/`. Each cell is the mean, with the individual runs in brackets.

| | Final setup: Qwen3.8-27B / Ultra / Ultra (5 runs) | Ultra on every step (3 runs) |
|---|---|---|
| **Quality** | **0.834** (0.778, 0.815, 0.858, 0.875, 0.843) | 0.805 (0.809, 0.798, 0.808) |
| Accuracy, all 29 | 83.7% (78.0, 82.0, 86.3, 88.0, 84.3) | 80.9% (81.1, 80.2, 81.3) |
| Accuracy, 24 tuning scenarios | 85.9% | 82.4% |
| Accuracy, 5 held-out scenarios | 73.3% | 73.4% |
| Hallucination rate | 0.4% | 0.5% |
| Forbidden statements made | 4 in 5 runs | 7 in 3 runs |
| Citation recall | 85.8% | 82.1% |
| Needed passages that reach the draft model | 88.7% | 86.8% |
| Open-question detection (unsettled scenarios) | 92% | 73% |
| Settled points raised as open, per run | 2.8 (none in s01 or s02; one in s03, run 5) | 2.7 |
| Cost per answer | $0.0186 | $0.0186 |
| Latency p50 / p95 | 66 s / 120 s | 62 s / 126 s |
| Failed answers | 0 of 145 | 0 of 87 |

Reproduce with `uv run python -m compliance_planner.cli eval-summary reports/eval/20261213-0*-final-run[1-5]` (and `…before-ultra-run[1-3]`).

**How to read it.**

- **The 0.80 bar is met on all 29 scenarios:** 0.834 on average; one of the five runs (0.778) was below it. Identical runs differ by up to 0.10, so single runs are not compared.
- **The final setup beats the strongest model on every step at the same cost:** +0.03 quality, and open questions are detected far more often (92% against 73%).
- **Almost nothing is invented:** 0.4% of final claims are not backed by their own quote, and every citation's page is filled in by the system.
- **The held-out scenarios score lower than the tuning ones** (73% against 86%). Two of them influenced prompt wording before a leak of test answers into the prompts was found and removed (see Evaluation method), so they are reported separately rather than mixed in.

**Pass rule, fixed before the final runs, and its outcome.** Mean quality ≥ 0.80 over 5 full runs on all 29 scenarios with the same judge, no reruns except provider errors, compared on the same commit, index and judge with 3 runs of Nemotron Ultra on every step.

| Criterion | Outcome |
|---|---|
| Mean quality ≥ 0.80 over 5 runs | **Met:** 0.834 |
| No settled point raised as an open question in s01–s03 | **Met for s01 and s02** in all 5 runs; s03 raised one settled point as open in 1 of 5 runs |
| s01–s03 state the four required facts, with no forbidden statement | **Met for s01 and s02** (all 5 runs). **Not met for s03:** in 3 of 5 runs it says each end user must provide a static IP, where the vendor's IP applies (see "What limits quality") |

The judge itself was checked: the author compared 40 of its verdicts from the first final run with the answers and agreed on 87.5% (Cohen's κ 0.74; `reports/judge-check/`). In 4 of the 5 disagreements the judge missed a point the answer made, so reported quality is, if anything, slightly low. An earlier scoring correction (forbidden statements asked in a separate call) is described in [docs/benchmark-history.md](docs/benchmark-history.md).

Quality is accuracy × (1 − hallucination rate).

### After the review: the three example questions

Nubra's review asked that s01–s03 be right in every run and that open questions hold only points the documents leave open. Three changes followed, each general (none names a scenario fact); the average cost per answer went down, not up:

- **Open-question filter.** One extra call sorts each open question into: the documents answer it, it asks for a referenced form, it is a value a named party sets, it is a fact about the scenario, or it is a real gap. Only real gaps stay.
- **"Registered or empanelled with whom" check, in code.** If a claim says "empanelled with the broker" and the cited page names only the exchange, the party is corrected and the page's sentence is quoted.
- **Later amendments carried into summary documents.** The 2026 trading-software circular repeats parts of older circulars word for word; its passages now carry the later amendment note too.

Five development runs of s01–s03 on the current code against the same scenarios in the five final runs, same judge:

| s01–s03, 5 runs each | Before | After |
|---|---|---|
| Open questions, all 15 answers | 49 | **3** |
| Open questions in s02 | 19 | **0** |
| s03 says the exchange empanels the algo provider | 2 of 5 | **5 of 5** |
| Cost per answer | $0.0251 | **$0.0244** |
| Median time per answer | 104 s | **87 s** |
| Accuracy: s01 / s02 / s03 | 1.00 / 1.00 / 0.55 | 1.00 / 0.92 / 0.25 |
| s03 says each end user must give a static IP | 3 of 5 | 3 of 5 |

**What it means.** The false open questions are nearly gone: each of the 46 removed was answered by the documents, asked for an annex's contents, asked for a value the documents leave to the exchange or broker, or asked about the scenario itself. One settled point is still raised as open in 1 of 15 answers, as before. Answers got cheaper and faster, because the step that settles open questions now has almost nothing left to settle. The empanelment error is fixed in every run. On replays of saved answers from the other tuning scenarios, the filter kept 17 of the 19 real open points (the 2 others were never raised as questions), and 4 of 4 in the held-out scenario that expects one.

**What it does not fix.** s03 still applies the static-IP rule to the app's users in 3 of 5 runs, and in 2 runs says the fintech needs its own SEBI registration; its score fell because the draft also left out the principal-and-agent point more often. The new checks changed nothing in those answers: the draft varies. The headline table above was measured before these changes and was not re-run.

## Cost per answer, before and after

Same 29 scenarios, same judge, cost recorded per step in every run.

| Step | Before: Ultra on every step | After: final setup |
|---|---|---|
| Understand | $0.0008 | $0.0012 |
| Draft | $0.0137 | $0.0132 |
| Verify | $0.0041 | $0.0041 |
| **Total per answer** | **$0.0186** (quality 0.805) | **$0.0186** (quality 0.834) |
| Total with Qwen3.8-27B at its OpenRouter price (what-if, below) | – | $0.0176 (−5%) |

**What drove it.** The draft step is 71% of the cost and needs the strongest model in every setup that passed. Qwen3.8-27B for understanding costs $0.0004 more than Ultra; the search chose it, but on single runs the gain is within noise. Verification is where money could be saved: Nemotron Nano cuts it to $0.0005 and an answer to $0.0155 (−17%), but over five runs it made 7 forbidden statements against 4, mostly wrong-party claims in s03, so the saving was spent on correctness.

**With OpenRouter pricing.** Qwen3.8-27B is listed on OpenRouter from DeepInfra at $0.15 / $1.875 per million tokens (13 Dec 2026). The understand step uses about 1,200 input and 71 output tokens per answer (`reports/pricing/understand-step-tokens.jsonl`), so at that price it costs $0.0003 instead of $0.0012, and an answer about **$0.0176 at OpenRouter's price (−5% against Ultra on every step)**. This is a repricing of measured tokens, not a separate run; the runs themselves paid $0.0186.

## Choices we made

Each row is a question we tested, on the 24 tuning scenarios unless noted, with the same judge. Identical runs differ by 0.05 to 0.10, so smaller differences are not treated as real.

| Question | What we measured | Decision |
|---|---|---|
| Which model for each step? | `optimize` on the final pipeline tried 8 of the 64 combinations of 4 models for $1.61. Its pick, Qwen3.8-27B / Ultra / Nano, scored 0.822 in one run. Five confirmation runs on all 29 scenarios gave it 0.808 with 7 forbidden statements; Qwen3.8-27B / Ultra / Ultra gave 0.834 with 4. | Kept Ultra as checker, by a rule fixed before the runs (mean ≥ 0.80 and no more forbidden statements). `config/selected.yaml` records why it differs from `reports/optimize.csv`. |
| Is a needed passage missing from search, or dropped later? | Each query contributed only its top 20 before fusion, so a passage ranked 25th for every query was lost. A sweep from 10 to 200 hits per query plateaus from 40 up. Deep clauses (e.g. 7.3.2.1.2.1) never name their subject. | Top 80 per query, and each passage searched with its parent clause titles. Needed-passage recall 87.8% → 90.5% with the same 24,000 characters. |
| Does a reranker help? | Reordering by the scenario: 85.1%; summed over the queries: 87.8%; a 50/50 blend with the fused score: 91.9% (one key point, within noise). | Not adopted by default; stays as an optional step. |
| Can the checker fix wrong-party claims? | Letting it see the party and restate a claim: 40 rewrites in two runs, 15 of them flipping a quantifier or negation, none fixing the target error. Allowing only keep or remove: −0.013 ± 0.058 per scenario. | Both reverted. The checker keeps or removes; it never rewrites. |
| Is the strong model needed as checker? | Ultra instead of Nano, with the two fixes below: forbidden statements in two runs fell from 6 to 2. | Adopted; confirmed by the five-run test above. |
| Do settled points appear as open questions? | The settle step once answered "does code written with an AI chatbot count as the client's own?" with a definition that never mentions AI. | A settled answer is accepted only if its passage names the question's subject. |
| Broken JSON from a model? | A trailing comma lost a whole answer; the judge, at temperature 0, repeated the same broken reply on every retry. | Trailing commas and unclosed keys are repaired; each judge retry says what was wrong, so the input changes. |
| Does model "thinking" help? | With a 2,000-token thinking budget: +0.014, 42% more output tokens, about 60% slower. Uncapped thinking overran the output limit and broke the JSON. | Not adopted. |
| Should the draft prompt ask for everything, or for what decides the case? | "Put the deciding requirements first": 0.790 against 0.769. | Kept; the gain is small. |
| Does the answer say which document it relied on? | The prompt asks for it, but the model left it out in every run of the two scenarios that test it most directly. Code now adds the sentence from the manifest whenever a cited document replaces or amends another. | Adopted: the task requires it, and it costs nothing. |
| Sampling settings? | The answering models ran at temperature 0.2 with a fixed seed; after the review the understand and draft models run at 0, the judge already did. | Temperature 0 kept; s03 still varies between runs, so the provider is not fully deterministic. |
| Can a model catch wrong-party claims after the draft? | After the review: one call checking every claim's parties caught the static-IP error in about 1 of 3 live runs, and rewrote two correct steps into the wrong form. | Removed. |
| Does putting the amending passage next to the amended one help? | The later document's passage placed straight under the passage it changes, with a note: the static-IP error rose from 3 of 5 to 5 of 5 runs. | Reverted. |

**The chosen setup.** Qwen3.8-27B for understanding, Nemotron Ultra for drafting and for the claim check, about 33 passages, reranker off. It averages quality 0.834 at $0.0186 per answer, the same cost as Ultra on every step at higher quality.

The reranker stays in the code as an optional step: setting `JINA_API_KEY` turns it on.

The search that chose these models is `reports/optimize.csv` (8 combinations). Earlier searches (NVIDIA-only, OpenAI-only, the first mixed search and one with the holdout excluded) are in the other `reports/optimize-*.csv` files; they used different judges, pipelines or versions of the evaluation set, so they are not comparable with the tables above. The full run history is in [docs/benchmark-history.md](docs/benchmark-history.md).

## What limits quality, and how to improve it

1. **Wrong-party claims.** In s03 the draft applies the general rule "clients must provide a static IP" to the users of a vendor's app, where the vendor's IP applies and document 12 limits client static IPs to investors who write their own algos. All needed passages reach the model; the quote is real, so neither the quote check nor the support check sees the wrong party. Fixed where code can decide it ("empanelled with whom", now right in every run). For the static IP, a warning on the passage, a model checking every claim's party, and reordering passages all failed (see Choices). A model check per claim adds cost and its own errors, and removing the claim still leaves the right party unsaid. The next step is in the draft itself: tell it which reader each rule addresses (a client writing its own algo, or a vendor's users) as data in the manifest, as the amendment notes already are.
2. **The draft model omits facts it has in front of it,** e.g. s21's generic algo ID, missed in all 5 runs with its passage retrieved. Next step: a pass that looks for missing requirements, every addition going through the quote and support checks.
3. **Answers vary from run to run:** the same setup scored 0.778 to 0.875. Setups should be compared scenario by scenario with a confidence bound, and `optimize` should run the five-run confirmation itself.
4. **Latency is about 66 s per answer.** Drafting dominates. Streaming the answer would help.
5. **State lives in one process.** The response cache, rate limiter and cost meter are in memory, so a second replica would not share them.
6. **The evaluation is small.** 29 scenarios and 5 held-out ones cannot detect effects under about 0.05. The judge agrees with the author on 87.5% of 40 checked verdicts, slightly on the strict side.

## Under load and when a provider fails

25 different scenarios were sent at once through the real pipeline, with models served locally on Ollama.

| Run | Requests | Succeeded | Rate limit respected | Token totals exact |
|---|---|---|---|---|
| Normal load (Qwen → Gemma fallback) | 25 at once | 25 of 25 | yes | yes |
| Primary model times out (model timeout set to 5 s) | 25 at once | 25 of 25, served by the fallback | yes | yes |
| Draft model hangs, default settings (real providers) | 1 | yes, in 281 s, drafted by the backup Nemotron Ultra | yes | yes |

With the default settings (300 s per request, model timeouts of 180–300 s), the first model of a step may use at most half of the time left and a timeout is not retried on it, so a hung model always leaves its backup the other half. A timed-out call is charged its input cost only, so the backup also fits under the request's cost cap.

Getting there surfaced six faults, all fixed and covered by tests: the rate limiter exceeding its own limit under timeouts, fallback firing only on errors and not at the rate limit, unusable model output not triggering fallback, the budget being overspent by provider-side token overhead, and a draft cut off at its output limit whose retry reserved a second full-length draft and crossed the $0.05 request cap (the retry now asks for half the length), and, with default timeouts, a hung model using the whole request deadline on its own retries so the backup was never called. The five final runs had no failed answer in 145. The story of each fault is in [docs/engineering-log.md](docs/engineering-log.md); raw rows are in `reports/eval/20261210-023109-normal-load/` and `…-024808-timeout-fallback-load/`.

## Evaluation method

`eval/scenarios.jsonl` holds 29 scenarios written by reading the documents, with 94 key points and 20 statements a correct answer must not make. Every gold answer was audited against the document text.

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
- **Open-question detection** = share of the 5 unsettled scenarios whose answer raises at least one open question. **Settled points raised as open** = open questions that the judge finds answered by one of the scenario's settled key points.
- **Judge**: Nemotron 3.5 Super at temperature 0. It is never a candidate for answering. 40 of its verdicts were checked by the author against the answers: 87.5% agreement.
- **Holdout**: 5 scenarios are excluded from the model search and reported separately. During development, facts from the gold answers were found written into the prompts. They were removed, and `tests/test_eval_set.py::test_prompts_do_not_contain_eval_answers` now fails if any prompt shares a five-word phrase or a number with a gold answer. Two held-out scenarios (s15, s19) influenced prompt wording before the removal, so they are not perfectly untouched.

Two known gaps against a stricter reading of the task: the judge does not check that a key point appears in the right one of the three lists, and citation recall is reported separately instead of being folded into accuracy.

## Design decisions

Each decision records the options considered and the reason for the choice. Decisions marked *measured* were taken from benchmark numbers.

| # | Decision | Alternatives considered | Reason |
|---|---|---|---|
| D1 | Precedence in a hand-checked manifest | Regex heuristics; LLM extraction at ingest | Exact and auditable for a fixed 16-document corpus; trivial to change. LLM extraction is the path if the corpus becomes open-ended. |
| D2 | Local index (`chunks.jsonl` + `embeddings.npy`, numpy + BM25) | Neo4j graph; SQLite FTS5 + sqlite-vec | About 1.5k passages fit in memory, and search takes milliseconds. A database service added operational weight without adding retrieval quality. |
| D3 | Local CPU embeddings (`BAAI/bge-base-en-v1.5`, fastembed) | Hosted embedding API | Query-time search does not depend on any external service, and there is no per-query cost. |
| D4 | Citations by source label; verbatim-quote check in code | Trust model-written citations; LLM-only verification | Removes invented pages and filenames by construction, and gives a deterministic hallucination signal. |
| D5 | Async from the first version (FastAPI + one shared `httpx.AsyncClient`) | Sync first, async later | Serving 25 parallel requests is a requirement, and converting sync code to async later amounts to a rewrite. |
| D6 | JSON through prompt + Pydantic validation + repair and retry | Provider-specific structured-output modes | Portable across OpenAI-compatible and Anthropic APIs, including small local models. |
| D7 | Benchmark before tuning | Tune by inspection | Changes to chunking, prompts or models are kept only if the numbers improve. |
| D8 | Sampling settings per model in config (`sampling: {temperature, top_p, seed}`); answering models at 0.2 with a fixed seed | Global temperature 0 | Each provider has different recommended values, so they live with the model entry; some reasoning models degrade at greedy decoding. A low temperature and a fixed seed keep runs comparable. |
| D9 | Document 16 marked `uncertain`: citable, flagged in the prompt, never prevails, ranked last | Treat as in force; exclude it | Its status could not be confirmed from the corpus. Excluding it loses content no other document has; trusting it fully risks citing a rule that is no longer current. |
| D10 | Footnotes removed by page layout (*measured*) | Regex on footnote wording ("Prior to its substitution … read as under") | The regex only knew one document's phrasing. Layout (smaller-than-body font in the lower part of the page) is document-independent. Measured: old-wording markers 42 → 0, page-furniture lines 342 → 84, source recall unchanged at 91.7%. |
| D11 | Exact-match response cache keyed on normalized scenario + config fingerprint, with single-flight | Semantic (embedding-similarity) cache; no cache | Compliance answers must not be reused for a merely *similar* question. The fingerprint covers prompts, models, sampling, retrieval constants, index and manifest, so any change invalidates old answers. Single-flight makes 25 identical concurrent requests cost one pipeline run. Failures are never cached. |
| D12 | Gateway: reserve-then-settle cost meter, exact 60 s sliding-window limits, retry with backoff then fall back along a per-step chain | Token bucket; check budget after each call | "Never overspend" only holds if cost is reserved *before* a call at its worst case. A token bucket admits a burst plus refill, up to twice the limit in one minute; a sliding window cannot. |
| D13 | Optional rerank step, on only when a key is set, with fallback to the unranked selection (*measured*) | Always-on reranker; a local CPU reranker | Once each query kept its top 80 hits, no reranker variant raised needed-passage recall beyond noise. It is opt-in and the service never depends on it. |
| D14 | The optimiser's pick is confirmed by five runs on all 29 scenarios before it replaces the current setup, under a rule fixed in advance (*measured*) | Accept the single passing run | One run on 24 scenarios has a spread of about 0.04, so setups 0.03 apart cannot be told apart; the single-run winner is often lucky. |
| D15 | The claim checker may keep or remove a claim, never rewrite it (*measured*) | Let the checker restate claims | Rewrites changed meanings (15 of 40) and nothing downstream checks the rewritten text. |

## Running it

### With Docker

```bash
git clone https://github.com/utkarshkgithub/compliance-planner.git
cd compliance-planner
cp .env.example .env              # add the keys named by api_key_env in config/models.yaml, and budgets
# edit config/models.yaml with your models (optional)
docker compose up                 # builds the index and the web UI on first run; service on http://localhost:8000

curl -X POST localhost:8000/v1/plan -H "Content-Type: application/json" \
     -d '{"scenario": "A fintech app wants to place orders for users via a broker API using one shared key."}'

docker compose run planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run planner python -m eval.run     # benchmark -> reports/eval.csv (+ full rows in reports/eval/<run>/)
docker compose run planner pytest                 # server tests
pip install ./client && pytest client/tests       # client tests
```

`optimize` answers every trial under the cost cap the service would apply to that combination. A combination with any answer refused by the cap cannot be selected, and `reports/optimize.csv` counts those answers in `cap_refusals`, so `optimize` never picks a model the service would then refuse.

`config/` and `reports/` are mounted from the host, so `optimize` writes `config/selected.yaml` and `reports/optimize.csv` there and `config/models.yaml` edits take effect on the next start without a rebuild. After changing code, rebuild with `docker compose up --build`. The service starts without any key; a request then fails with an error naming the missing variable.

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
uv run python -m compliance_planner.cli judge-sample --report reports/eval/<run> --n 40   # verdicts to check by hand
uv run python -m compliance_planner.cli judge-agreement --dir reports/judge-check          # after filling labels.csv
uv run python -m compliance_planner.cli eval-summary reports/eval/<run1> reports/eval/<run2> …   # mean, min, max over runs

# 6. Tests (no model or network needed)
uv run pytest                                  # server tests
pip install ./client && pytest client/tests    # client tests
```

### Python client

`pip install ./client`. Requests and responses are typed pydantic objects, and the same `PlanRequest` works with the sync and async clients. It is checked with the server's own rules (scenario of 10 to 4,000 characters, cost cap ≥ 0) before anything is sent.

```python
from compliance_planner_client import AsyncCompliancePlannerClient, CompliancePlannerClient, PlanRequest

request = PlanRequest(scenario="A broker wants to let retail clients run their own algos via API.", max_cost_usd=0.05)

with CompliancePlannerClient("http://localhost:8000") as client:
    answer = client.plan(request)                  # PlanResponse

async with AsyncCompliancePlannerClient("http://localhost:8000") as client:
    answer = await client.plan(request)            # PlanResponse
```

A plain scenario string (`client.plan("…", max_cost_usd=0.05)`) still works and goes through the same checks. A call waits by default for the server's request limit plus 30 s for the work after the last model call: 330 s, or `REQUEST_TIMEOUT_S` + 30 s when that variable is set where the client runs (`timeout=` on the client or per call overrides it). So an answer the server finishes at its limit, for example from a fallback model, still arrives. A timed-out plan request is not retried, because the server may still be working on it.

Benchmark reports are written to `reports/eval/<timestamp>-<label>/` (`summary.json` plus per-scenario rows with the full answers), and the latest run's per-scenario numbers also to `reports/eval.csv`. The committed `reports/eval.csv` holds the five final runs (`eval-summary … --csv reports/eval.csv`).

### Configuration

**Models in use.** `config/models.yaml` lists six models. `optimize` chose among the first five; the sixth is the judge. Prices are the providers' published per-token list rates and are what the cost cap and the reported cost per answer are computed from.

| `id` | Provider model | Role in the chosen setup | Price in / out (USD per M tokens) | Requests / tokens per min | `timeout_s` | Sampling | `extra_body` |
|---|---|---|---|---|---|---|---|
| `qwen3.8-27b` | `qwen/qwen3.8-27b` (Groq) | Understand | 0.80 / 4.00 | 30 / 8,000 | 180 | T 0.2, top_p 0.95, seed 42 | none |
| `nemotron-ultra` | `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA) | Draft and claim check | 0.50 / 2.50 | 6 / 400,000 | 300 | T 0.2, top_p 0.95, seed 42 | thinking off |
| `nemotron-nano` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (NVIDIA) | First fallback for every step | 0.05 / 0.20 | 15 / 400,000 | 180 | T 0.2, top_p 0.95, seed 42 | thinking off |
| `gpt-oss-120b` | `openai/gpt-oss-120b` (Groq) | Fallback | 0.33 / 0.71 | 30 / 8,000 | 180 | T 0.6, top_p 0.95 | none |
| `gpt-oss-20b` | `openai/gpt-oss-20b` (Groq) | Fallback | 0.17 / 0.36 | 30 / 8,000 | 180 | T 0.6, top_p 0.95 | none |
| `nemotron-super` | `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA) | Judge in `eval` and `optimize` only | 0.15 / 0.50 | 15 / 400,000 | 300 | T 0.0 | thinking off |

Why these values:

- **Temperature 0.2, top_p 0.95, seed 42 for the answering models.** Low enough that repeated runs stay comparable, without the greedy decoding (temperature 0) that some reasoning models degrade under. The fixed seed narrows run-to-run spread but does not remove it (about 0.05 to 0.10 in quality between identical runs).
- **Temperature 0.0 for the judge.** Scores must be as repeatable as possible. Because a judge at 0 repeats a broken reply word for word, each judge retry states what was wrong, so the input changes.
- **gpt-oss at 0.6 / 0.95 without a seed.** These are search candidates and fallbacks, not primary models in the chosen setup, so their sampling was not tuned; they run at common reasoning-model values.
- **`extra_body: {chat_template_kwargs: {enable_thinking: false}}`.** Turns off hidden reasoning on the Nemotron models. With it on, a model spent its whole 1,024-token understand allowance thinking and returned nothing; a capped 2,000-token thinking budget gained only +0.014 quality for 42% more output tokens and was about 60% slower (see "Choices we made").
- **`timeout_s` 300 for Ultra and the judge, 180 for the rest.** Ultra writes the longest outputs (drafts of up to 8,192 tokens) and the judge reads full answers; the others handle short calls.
- **`limits`.** The provider's free-tier rate limits. The gateway enforces them with an exact 60-second sliding window per model and orders each step's chain by how soon a model can start. Groq's 8,000 tokens per minute is why its models cannot draft (a draft prompt is about 10,000 tokens) and are used only for short steps.

Output limits are set per step in code, not per model: understand 1,024 tokens, draft 8,192, claim check and open-question settling 2,048 each, judge 4,096. A reply cut off at its limit is retried once with half the allowance and a request for a shorter answer.

**Fields of a model entry.** Adding or swapping a model is a config change only:

```yaml
models:
  - id: qwen3-8b-local
    api: openai
    base_url: http://localhost:11434/v1
    api_key_env: ""
    model: qwen3:8b
    price_per_million_tokens: {input: 0.0, output: 0.0}
    limits: {requests_per_minute: 30, tokens_per_minute: 200000}
    timeout_s: 300
    sampling: {temperature: 0.6, top_p: 0.95, seed: 42}
```

| Field | Required | Default | Meaning |
|---|---|---|---|
| `id` | yes | | Name used in `selected.yaml`, `MODEL_ID`, `JUDGE_MODEL_ID` and reports; must be unique |
| `api` | yes | | `openai` (Chat Completions, any compatible host) or `anthropic` (Messages API) |
| `base_url` | yes | | Endpoint including the version prefix, e.g. `https://integrate.api.nvidia.com/v1` |
| `model` | yes | | Model name as the provider expects it |
| `api_key_env` | no | none | Name of the env variable holding the key; `""` for a keyless local server. A model whose key is missing is skipped |
| `price_per_million_tokens` | yes | | `{input, output}` in USD; `0` for a free or local model. Used to reserve worst-case cost before each call and to report cost |
| `limits` | yes | | `{requests_per_minute, tokens_per_minute}`, enforced by the gateway |
| `timeout_s` | no | 120 | Per-call timeout, shortened if the request deadline is nearer; a timed-out call goes straight to the next model in the chain |
| `sampling` | no | not sent | `{temperature, top_p, seed}`; any value left out is not sent, so the provider default applies. `seed` is sent only for `api: openai` |
| `extra_body` | no | `{}` | Provider-specific request fields, sent as-is |
| `max_tokens_param` | no | `max_tokens` | Name of the output-limit field; OpenAI's newer models need `max_completion_tokens` |
| `headers_env` | no | `{}` | Extra request headers, `{Header-Name: ENV_VAR}`; the value is read from the env variable |

**Choosing models per step.** Without `config/selected.yaml`, the first model in `models.yaml` (or `MODEL_ID`) serves every step and the other models are its fallbacks. `optimize` writes `config/selected.yaml`, which sets them per step:

| Field | Meaning |
|---|---|
| `steps` | Primary model for `understand`, `draft` and `verify` |
| `fallbacks` | Per step, the models tried in order when the primary fails, times out, is rate-limited or returns unusable output |
| `min_quality`, `met_min_quality` | The quality floor `optimize` was run with, and whether the choice meets it |
| `metrics`, `generated_at` | Record of the measured result (judge, quality, accuracy, hallucination rate, cost, latency); the service does not read them |

If `selected.yaml` names a model that `models.yaml` does not define, it is ignored with a warning until `optimize` is re-run. `JUDGE_MODEL_ID` (or `--judge`) names the model that scores answers in `eval` and `optimize`. It is required, so every reported number has a known, fixed judge; `optimize` never uses it as a candidate and records it in `selected.yaml`. To point at a different models file, set `MODELS_CONFIG`.

**Environment variables.** These are listed in `.env.example`:

| Variable | Purpose |
|---|---|
| `DOCUMENTS_DIR` | Location of the documents |
| `INDEX_DIR` | Location of the built index |
| `MODELS_CONFIG`, `MODEL_ID`, `JUDGE_MODEL_ID` | Model selection |
| `EMBEDDING_MODEL` | Embedding model for the index and queries |
| `DEFAULT_MAX_COST_USD` | Per-request cost cap when a request does not set one. Unset or `auto` (the default): the most one answer can cost with the configured models (the dearest model of each step's chain, the largest prompt each step can build, every call made twice), so a costlier model works without changing it. It is logged at startup: $0.20 with the models above, against a real cost of about $0.02 per answer; a dearer model raises it in proportion. A number fixes it; the service warns at startup when that is below what one answer can cost |
| `PER_REQUEST_CAP_USD` | Upper bound on any request's cap; a request may lower it, never raise it. Unset: the default cap |
| `TOTAL_BUDGET_USD` | Spend limit across all requests of one running service (unset = none) |
| `SELECTED_CONFIG` | Per-step model file (default `config/selected.yaml`) |
| `AS_OF_DATE` | Date that decides which rules are in force (default: today) |
| `MAX_RETRIES`, `RETRY_MAX_DELAY_S`, `RATE_LIMIT_MAX_WAIT_S`, `REQUEST_TIMEOUT_S` | Retries, backoff, how long a call may wait for a rate limit before falling back, and the request deadline |
| `FRONTEND_DIR` | Built web UI, served at `/` when present (default `frontend/dist`) |
| `HISTORY_DB` | SQLite file holding answers saved from the web UI (default `data/history.db`) |
| `NVIDIA_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY` | Provider keys, named by each model's `api_key_env` |
| `JINA_API_KEY`, `RERANK_MODEL` | Turns on the optional rerank step and picks its model (default `jina-reranker-v3.5`) |
| `MAX_SOURCES` | Upper bound on passages given to the draft model (default 40); normally the 24,000-character budget is reached first |

### API

`POST /v1/plan` takes `{"scenario": str, "max_cost_usd": float?}` and returns `plan`, `not_allowed`, `open_questions` and `usage`, exactly as specified. Errors use `{"error": {"type", "message"}}`:

| Status | `type` | When |
|---|---|---|
| 422 | `invalid_request` | Bad input |
| 402 | `budget_exceeded` | The request's cost cap cannot pay for the next model call, or for the draft and its two checks (refused before the draft is paid for, never returned unchecked), or `TOTAL_BUDGET_USD` is used up. The message names the setting to raise |
| 429 | `rate_limited` | The provider rate-limited the call |
| 502 | `upstream_error`, `upstream_rejected`, `model_output_invalid` | Provider failure, rejected request, or unusable model output after one repair attempt |
| 504 | `upstream_timeout` | The provider timed out |
| 500 | `internal_error` | Unexpected error |

**Reranker.** Set `JINA_API_KEY` to turn on the rerank step (`RERANK_MODEL`, default `jina-reranker-v3.5`). With no key, or if the call fails or times out, the service uses its unranked selection and logs it. `MAX_SOURCES` sets how many passages the draft model receives.

**Provider limits.** The understand model's host has a low free-tier output limit. When a call is refused, the gateway falls back to the next model in `config/selected.yaml` and the request still completes.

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
config/selected.yaml            model per step, written by optimize; final choice confirmed by five runs
config/experiments/             fixed setups used as baselines (e.g. Ultra on every step)
optimize.py, eval/run.py        `python -m optimize` and `python -m eval.run` shortcuts for the CLI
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
docs/                           write-up (PDF), engineering log, benchmark history, images, diagram source
reports/                        model-search tables, evaluation runs, judge check, token measurements
tests/                          unit and API tests (fake model, fake index)
```
