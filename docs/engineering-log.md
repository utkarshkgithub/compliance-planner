# Engineering log

A running record of what failed, why it failed, and what I changed. Entries are in the order I hit them. Numbers come from the benchmark reports in `reports/eval/`.

---

### 1. Guessing document precedence with regex was not auditable

**What failed.** The first version inferred "this document supersedes / amends that one" with about 300 lines of regex over the cover pages of each document.

**Why.** Every wrong guess silently hid a rule that was still in force or surfaced one that was not. And I could not tell which guesses were wrong without reading the documents anyway.

**What I did.** I read the opening pages of all 16 documents and wrote the relationships into `documents/manifest.yaml`: superseded, amended by (with scope), subordinate to. A loader validates the file and tests pin the key links. For a fixed corpus of 16 files, a hand-checked file is exact and easy to change.

**Learning.** Where the facts are few and stable, write them down as data instead of inferring them.

### 2. A graph database added weight without adding retrieval quality

**What failed.** The original design stored chunks in Neo4j and walked "amended-by" edges.

**Why.** About 2,000 chunks fit in memory. The only graph query I needed was a one-hop lookup that a dictionary does. The database also meant one more service to run for every test and every deployment.

**What I did.** I replaced it with `chunks.jsonl` + `embeddings.npy`, BM25 plus cosine similarity fused by reciprocal rank, and amendment lookups from the manifest.

### 3. Long model calls came back empty

**What failed.** Requests that ran longer than about 150 seconds returned an empty body instead of an answer.

**Why.** The gateway in front of the GPU server answers long requests with an HTTP 303 redirect to a result URL. My HTTP client did not follow redirects, so it treated the redirect page as the response.

**What I did.** I turned on redirect following in the single shared `httpx.AsyncClient` and left a comment explaining why.

**Learning.** Check the status code before trusting a response body. "Empty" was a symptom, not the bug.

### 4. I ran the model with greedy decoding against its own guidance

**What failed.** Every call used `temperature: 0`, a hard-coded default.

**Why.** Qwen's documentation for qwen3 in thinking mode says not to use greedy decoding, because it degrades quality and can cause endless repetition. It recommends temperature 0.6 and top_p 0.95.

**What I did.** Sampling settings are now optional per model in `config/models.yaml`, as `sampling: {temperature, top_p, seed}`; values left unset are not sent. qwen3 runs at the recommended values with a fixed seed, so repeated runs stay comparable. Nothing about sampling is hard-coded any more.

**Learning.** Check the model card before picking settings; defaults that are right for one model are wrong for another.

### 5. My own quote verifier was throwing away correct answers

**What failed.** In the baseline, the code quote check dropped 20 of 85 drafted claims, and accuracy was only 66.5%. When I read the answers next to the gold set, one scenario (an analyst using AI tools) had drafted all three correct obligations. All three were then deleted by the verifier.

**Why.** Of the 29 rejected citations:
- 22 were real quotes the model had shortened with "...". The verifier only accepted one continuous match.
- 1 was near-verbatim ("Broker" for "Brokers"), but `difflib.SequenceMatcher` aligned the quote against the whole chunk instead of finding the best window, so the match scattered and failed.
- 2 were real text attributed to the wrong source label.

**What I did.**
- A quote shortened with an ellipsis is accepted when every part appears in the source, in order. The returned quote is rebuilt from the document's own text.
- Fuzzy matching uses local alignment (`rapidfuzz.partial_ratio_alignment`).
- A quote under the wrong label is reassigned when exactly one source contains it. An ambiguous match is not guessed.

Replaying the baseline's rejected citations, 23 of 29 now pass. The 6 still rejected are genuine paraphrases, which should be rejected.

**Learning.** A safety check can quietly become the biggest source of error. I only found this by reading failures by hand instead of trusting the aggregate number.

### 6. Old regulation wording could be quoted as current

**What failed.** The consolidated RA Regulations keep the earlier text of amended clauses in footnotes ("Prior to its substitution, clause (u) read as under: …"). That text was indexed like any other passage.

**Why.** A model asked about a clause could quote the superseded wording, and the quote check would pass it, because the text really is in the PDF.

**What I did first.** At ingestion, a regex cut the old wording from those footnotes and kept the "Substituted by … w.e.f. <date>" note. All 42 such passages went away.

**Why I replaced it.** The regex matched one document's phrasing. It was a hand-written rule for one PDF, and the next amended document would phrase its footnotes differently. I switched to page layout: footnotes are set in a smaller font than the body text and sit in the lower part of the page. Ingestion now finds each document's body font size and drops the trailing run of smaller lines in the lower 60% of the page. Measured against the regex: old-wording markers 0 (the one remaining "read as under" is real text in the corrigendum), stray page-furniture lines 342 → 84, source recall unchanged at 91.7%. The four scenarios that touch amended clauses gave no stale citations. That sample is too small to show an accuracy change either way.

### 7. A document of uncertain status had full authority

**What failed.** The June 2026 SEBI chapter on trading software is a tracked-changes copy, with no issue number or effective date. It was marked in force at SEBI level, so it could override NSE circulars.

**What I did.** I added an `uncertain` status to the manifest. The document can still be found and cited. The prompt is told it never prevails over an in-force circular and that an answer resting on it alone must say so. Its passages also fill source slots last.

### 8. I assumed retrieval misses came from too few source slots; they did not

**What I measured.** Four scenarios miss a gold page. Raising the number of sources from 18 to 24 to 30 changed nothing: recall stayed at 91.7%. Taking more results per query raised recall (6 → 10 results: 96.6%; 20 results: 98.9%), but at 2.7× the prompt size.

**Why it matters.** The missing pages rank too low, so chunk quality or reranking is the lever, not more context. I'm keeping the measurement to decide between a clause-aware chunker and a reranker.

### 9. The judge is the model under test

**Risk.** qwen3:8b both writes and grades the answers. Since I added an in-pipeline "does the quote support the claim" check that uses the same model, a falling hallucination rate could partly be the model agreeing with itself.

**What I did.** I checked the judge's key-point verdicts by hand on 6 answers. It was right on all of them: every missed point really was missing. The hallucination number stays provisional until a judge from a different model family grades it.

### 10. Loosening the support check made answers worse, not better

**What failed.** Adding an LLM support check (each claim against its quote) cut the hallucination rate from 28% to 8%, but accuracy fell from 66.5% to 54.9%. I assumed the check was too strict, softened its prompt to accept "the core of the claim", and re-ran the whole set.

**Why.** Accuracy did not move (55.0%), hallucinations went back up to 13.6%, and one statement the scenario forbids got through. Most of the lost accuracy was the model paraphrasing inside its quotes. The code check correctly rejects those quotes, and no checker setting can bring them back.

**What I did.** I reverted to the strict prompt. The gap to work on is in generation (quoting verbatim, completeness), not verification. The lesson: change one thing and measure it before assuming where the loss comes from.

### 11. A token bucket does not enforce a per-minute limit

**What failed.** My rate limiter's test sent 100 requests at a 60-per-minute limit and found 62 inside one 60-second window.

**Why.** A token bucket starts full and refills continuously, so a burst plus the refill can reach almost twice the limit inside a single minute. A provider that counts per minute rejects that.

**What I did.** I replaced it with an exact sliding window: a call waits until the total over the last 60 seconds leaves room for it. Token estimates are corrected to the real count after each call, so an over-estimate does not keep capacity booked.

### 12. Reserving the estimated cost did not guarantee "never overspend"

**What failed.** Under 50 parallel requests against a $3 budget, the meter ended at $3.30.

**Why.** Each call reserved its cost before running, but the reservation used my estimate of input tokens. The provider reported more tokens than I estimated, because chat templates add tokens that the prompt text does not show. The reservation was not a true upper bound.

**What I did.** The gateway now learns each model's hidden per-call overhead from the token counts the provider reports, and adds it to later reservations. The overhead only ever grows. An overrun counter makes any miss visible, and the test asserts it stays at zero after the first call.

### 13. A 429 is not always a rate limit

**What failed.** The first real call to a hosted per-token model worked. Every call after that returned HTTP 429, and my client retried them as rate limits.

**Why.** The body said the account's plan credits do not cover per-token usage. It was a billing refusal, and retrying cannot fix that. I had mapped every 429 to "rate limited" without reading the body.

**What I did.** I stopped and asked for billing to be enabled instead of working around it. The gateway should treat this response as non-retryable and move straight to the next model in the chain.

### 14. A model that answered badly never triggered fallback

**What failed.** In the first parallel load test, all 25 requests failed with "invalid JSON", although a second, working model was configured as fallback.

**Why.** The primary (Qwen3.5-9B) is a reasoning model. With the decompose step's 1,024-token cap it spent every token thinking and returned empty content. My gateway only fell back on transport failures (429, 5xx, timeouts). An HTTP 200 with useless content counted as success, so the request failed on the primary alone.

**What I did.** When a model's output is still invalid after the one repair attempt, the step now moves to the next model in its chain. On the rerun, 25 of 25 succeeded and 64 calls were answered by the fallback.

### 15. The fallback model was asleep

**What failed.** After that fix, all 75 fallback calls failed with `503 no upstreams available`.

**Why.** The hosted fallback endpoint scales to zero after 5 idle minutes, and a cold start takes about 3 minutes. While starting, it rejects requests instead of queueing them. Two retries with 1 and 2 second backoff could not wait that out.

**What I did.** I made retries configurable (`MAX_RETRIES`, `RETRY_MAX_DELAY_S`) and reran with the endpoint warm. The real lesson is operational: a fallback that is cold when the primary fails is no fallback. In production it needs a warm minimum or a provider that does not scale to zero.

### 16. The rate limiter broke its own limit when the provider failed

**What failed.** With the primary timing out on every call, the load test counted 55 calls to it inside one 60-second window, against a limit of 30. The unit tests had passed.

**Why.** The limiter took a request slot first and then waited for token capacity. Under timeouts, many calls held request slots while queueing for tokens. Each timeout returned its tokens, so the queued calls started together, and the provider saw a burst. My first regression test did not reproduce it: it used a fake clock that advanced time for everyone at once, which cannot model calls that hold capacity while others wait.

**What I did.** A call is now admitted only when both the request and token limits have room, and both are booked at the same instant. I replayed the exact load pattern at 100× speed against both versions: 55 starts in a window on the old limiter, 30 on the new one. That replay is now the regression test, and it fails on the old code. The rerun of the real load test showed 30 of 30.

### 17. Load beyond the limit queued up instead of falling back

**What failed.** My gateway respected every model's rate limit, but when the primary was at its limit, calls simply waited for it. With 40 parallel requests the median request took 8 minutes while the fallback model sat mostly idle. The guide asks for fallback on error, rate limit or timeout, and for a clean `rate_limited` error when waiting would exceed the timeout. I had treated rate limits as something to wait out.

**Why.** Fallback was wired only to failures (429, 5xx, timeouts, unusable output). A model at its own client-side limit never failed. It just made callers wait, and nothing bounded how long.

**What I did.** Before each call, the limiter estimates the wait, counting calls already queued. A model that would make the call wait longer than 5 s passes it to the next model in the chain. A request that no model can serve before its deadline fails at once with 429 and makes no provider call. Same 40 requests, same models: wall time 580 s → 206 s, p50 latency 482 s → 128 s, both models at exactly 20 of 20 requests in their busiest minute.

**What else it showed.** The hosted model returned 429s even though we never sent it more than 20 requests a minute. Its real limit is lower than the one I configured. The client-side limit is only as good as the number in the config.

### 18. The eval died on one bad judge reply

**What failed.** I started a full comparison of qwen3:8b against Nemotron Ultra for drafting, judged by Nemotron Super. The baseline crashed at scenario 24 of 29 and the Ultra run at its first scenario, both because the judge once returned no verdict I could parse. All results are written at the end, so both runs were lost.

**Why.** Super is a reasoning model. On a short test it answered correctly with thinking on or off, so I can't prove the cause, but long inputs leave little room after reasoning. And my harness treated one unreadable reply as fatal for the whole run.

**What I did.** The judge now runs with thinking disabled, gets three attempts, and its last output goes into the error so the next failure is diagnosable.

### 19. One slow scenario ended the eval

**What failed.** On the rerun, both runs stopped on the 300 s request deadline: the baseline after 19 scenarios, the Ultra run after 1. Two evals shared one T4, and Ultra takes around 240 s to draft.

**Why.** The eval let any exception from the planner escape. The 300 s limit is right for the live API but has nothing to do with answer quality.

**What I did.** A failed scenario is now scored 0, listed under `failed` and kept in the report, and the eval can raise the deadline with `REQUEST_TIMEOUT_S`. A test covers a run where every scenario fails. The compute credit ran out before the third attempt finished, so the comparison itself is still open.

**What I learned.** A benchmark harness should be at least as fault-tolerant as the service it measures. Otherwise an hour of compute disappears into a single exception.

### 20. First budgeted `optimize` run (NVIDIA catalog): reasoning models and the 0.80 bar

**What happened.** Running `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` across five NVIDIA-hosted models (`nemotron-lightning`, `nemotron-nano`, `inkling-2-mini`, `nemotron-ultra`, `step-5-preview`, judged by `nemotron-super` with all models priced at commercial reference rates) evaluated 19 combinations (12 pilot, 7 full) for `$4.69` total without hitting the `$5.00` cap. No combination cleared `0.80`. The best full-eval configuration was `nemotron-ultra` (`understand`) + `nemotron-ultra` (`draft`) + `inkling-2-mini` (`verify`) at **quality `0.774`** (`78.7%` accuracy, `1.7%` hallucination rate, `$0.0126/answer`, `p50 86.2 s`).

**Why.**
- `step-5-preview` and `inkling-2-mini` ran with reasoning enabled by default and exhausted `max_tokens` thinking before emitting JSON (`char 0` empty content: `step-5-preview` scored `0/29` on `draft` and failed `9/29` on `decompose`; `inkling-2-mini` scored `0/6` on pilot `draft`).
- Even with a 550B drafter (`nemotron-ultra`), the current page-bounded regex chunker's `89.9%` source recall caps accuracy below `0.80`.

**Next.** Drop the models that cannot return structured JSON reliably (`step-5-preview`, `inkling-2-mini`) and introduce Groq-hosted reasoning models (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`) verified against the live API key, noting Groq's `8,000` TPM free-tier ceiling makes it usable for `understand`/`verify` while `nemotron-ultra` remains needed for 10k-token `draft` calls.

**Follow-up.** After dropping those two models and adding `gpt-oss-20b`, `gpt-oss-120b` and `qwen3.8-27b`, the search passed: Nemotron Nano (understand) + Nemotron Ultra (draft) + Nemotron Nano (verify) reached quality 0.85 on all 29 scenarios (0.0% hallucination, $0.0102 per answer), after 13 combinations and $1.02 of the $5 budget (`reports/optimize-first-search.csv`, `config/selected.yaml`).

### 21. A pilot pass could be reported as meeting the bar

**What failed.** A review of the optimizer found that if a combination passed the 6-scenario pilot but every full-set confirmation failed, or the budget ran out first, that pilot result was written to `selected.yaml` with `met_min_quality: true`. Six scenarios are not evidence of 0.80.

**What I did.** Only a pass on the full evaluation set now meets the bar. A pilot-only pass can still be the best effort when the budget runs out, but it is marked as not meeting the bar. Two tests cover both cases; both fail on the old code. The judge is also excluded from the candidates by default, so it never grades its own drafts.

### 22. Another model set made the service refuse to start

**What failed.** `selected.yaml` names the models the search chose. Anyone who replaces `models.yaml` with their own models, which is exactly how the service is meant to be used, would get a startup error, because the selection names models that no longer exist.

**What I did.** A selection that names unknown models is now ignored with a warning, and the configured models are used until `optimize` is re-run. A malformed selection still fails with a clear error.

### 23. Eval answers had leaked into the prompts

**What failed.** While closing the review gaps, a batch of prompt edits wrote facts from the eval set straight into `PLAN_SYSTEM`, `SUPPORT_SYSTEM`, `RESOLVE_SYSTEM` and `DECOMPOSE_SYSTEM`: the 10 orders-per-second threshold, the generic algo ID, multi-broker algo ID reuse, a fee clause and an advance-fee clause (from held-out scenarios s19 and s15), and named cases such as AI-written code and copy trading. Scores went up, but for the wrong reason: the prompts were answering the test.

**How I found it.** Reading the prompt diff line by line against `eval/scenarios.jsonl`.

**What I did.** I rewrote every prompt as general rules that name no scenario, number, clause or circular (for example "an updated operative clause prevails over template wording", "apply each rule only to the actor it is written for", "never infer allowed / not allowed / no fee from silence"). A new test, `test_prompts_do_not_contain_eval_answers`, fails if any `*_SYSTEM` prompt shares a five-word phrase or a two-digit-or-longer number with a gold key point, evidence phrase or forbidden statement. It fails on the leaky prompts and passes on the current ones. I regenerated `data/eval/queries.json` with the clean understand prompt. From then on I diagnosed on the 24 tuning scenarios only.

**Disclosure.** Two held-out scenarios (s15, s19) influenced prompt wording before the leak was removed, so they are not perfectly untouched. I kept them in the held-out set and report them separately rather than swap in new scenarios after seeing results.

### 24. Facts the answer needed never reached the drafter

**What failed.** With clean prompts, 12% of the key points' evidence passages were not among the passages given to the drafter.

**Why.** Two separate causes. Each search phrase contributed only its top 20 hits before the lists were merged, so a passage ranked 25th for every phrase (relevant to all of them, top for none) was dropped. And deeply numbered clauses such as 7.3.2.1.2.1 say "Registration certificate as a Research Analyst" without ever saying "black-box algo"; that context lives in the parent clause.

**What I did.** Each phrase now contributes its top 80 before the merge (a sweep from 10 to 200 shows a plateau from 40 up), and each passage is searched with its parent clause titles prepended (the drafter still quotes only the clause's own text). Evidence recall on the tuning set rose from 87.8% to 90.5% with the same 24,000-character context. Rerankers did not help: a hosted cross-encoder reordering by the scenario alone scored 85.1%; summed over the search phrases 87.8%; a 50/50 blend with the fused score 91.9% (one key point, within noise). No reranker ships.

### 25. Broken JSON lost good answers

**What failed.** One long draft ended with a comma before a closing bracket; the retry pushed the request past its cap and the scenario scored 0. The judge once returned `{"id: 2, ...` and, running at temperature 0, repeated the identical broken reply on every retry, so a correct answer was scored as a failure.

**What I did.** The JSON reader removes trailing commas and closes an unterminated key before giving up. Each judge retry now says which attempt it is and what was wrong, so a deterministic model sees a different input and can answer differently.

### 26. Settled points were listed as open, and one open point was "settled" wrongly

**What failed.** The step that checks whether an open question is answered by the documents once settled "does code written with an AI chatbot count as the client's own programming?" with the general definition of tech-savvy investors, which never mentions AI. The resulting plan step was a forbidden statement.

**What I did.** The settle step must name the question's subject, and code accepts the settlement only if the cited passage names that subject. The forbidden statement disappeared in the following runs.

### 27. Fixing wrong-party claims by rewriting them made answers worse

**What failed.** In s03 the drafter applies "clients must provide a static IP" to every user of a fintech app, although the same page allows the vendor's IP for algos from an empanelled provider, and a later circular limits client static IPs to investors who write their own algos. The quote is real, so the quote check and the support check both pass it.

**What I tried.** (a) The drafter states who must act for each item, and the checker sees that party plus other retrieved passages on the same subject, and may restate a claim for the right party. (b) The same, but the checker may only keep or remove a claim, giving a reason.

**What happened.** In two runs (a) rewrote 40 claims; 15 rewrites changed a quantifier or negation (for example "not permitted in the commodity derivatives segment" became "not permitted in any segment") and 11 added words found in neither the claim nor its quote. None of the 40 fixed the static-IP claim. (b) removed the rewrites but, compared scenario by scenario with the version without either change, was no better (−0.013 ± 0.058). Both were reverted. The static-IP error remains the main known failure: it appeared in 3 of the 5 final runs.

**What I learned.** Letting a checker rewrite text gives it a way to introduce errors that no later step catches. Removing is safer than rewriting, and two runs cannot show a difference of a few points.

### 28. A cut-off draft could not afford its own retry

**What failed.** One draft ran to the 8,192-token output limit, so its JSON was incomplete. The retry reserves its worst-case cost before calling: a second full-length draft. With the first attempt already spent ($0.027), the reservation crossed the $0.05 request cap and the request failed without an answer.

**What I did.** When an answer is cut off at the length limit, the retry asks for a shorter answer with half the output allowance, so its worst case fits the cap.

### 29. Re-running the optimiser on the final pipeline

**What happened.** Moving the claim check to the strongest model made the selected setup cost the same as the strongest model on every step ($0.0186 per answer each). I re-ran `optimize` (minimum quality 0.80, $5 cap, judge excluded from the candidates). It tried 8 setups for $1.61. The provider rejected the long draft prompt for Qwen and gpt-oss-120b as too large for the account's tier (HTTP 413), so those drafts scored 0 for a provider limit, not their quality. Three setups with the small model as checker scored 0.787, 0.789 and 0.797 on a single 24-scenario run; the fourth, Qwen / Ultra / Nano, scored 0.822 and was selected at $0.0164 per answer.

**Why that is not enough.** One run on 24 scenarios has a standard error of about 0.04–0.05 (the same setup scored 0.778–0.875 across five runs), so four setups between 0.787 and 0.822 are not distinguishable, and the one that crossed the line may have done so by chance. I therefore ran the selected setup five times on all 29 scenarios before accepting it. Rule fixed in advance: it replaces the current setup only if its five-run mean is at least 0.80 and it produces no more forbidden statements than the current setup did (4 in 5 runs).

**Result.** Rejected. Over five runs the cheaper setup averaged 0.808 (0.747–0.867) at $0.0155 per answer, 17% below the current $0.0186; almost all of the saving is the check step ($0.0041 → $0.0005). It produced 7 forbidden statements against 4, so it fails the rule. s03 broke in four of five runs, twice with the wrong-party claim that the fintech needs its own SEBI registration. Four answers also hit the plan step's request deadline in two runs (s13, s12, s27, s29). I restored the Ultra checker; `config/selected.yaml` records why it differs from `reports/optimize.csv`. The cheaper checker is not good enough at catching wrong-party claims, which matches what the earlier checker experiments showed.

### 30. With default settings, a hanging model was never replaced by its backup

**What failed.** The timeout load test (entry 16) set the model timeout to 5 s. With the default settings it could not work: a model may take 180–300 s per call, a timeout was retried on the same model twice, and the whole request has 300 s. A model that hung used the deadline on its own retries and the request failed with "deadline passed"; the backup was never called. When I forced the draft model to hang (a local endpoint that accepts the connection and never answers), the request also hit the cost cap: the timed-out call was charged its full worst case, including output it never produced, which left no room under $0.05 for the backup.

**What I did.** A timeout now goes straight to the next model instead of being retried, and the first model of a chain with a fallback may use at most half of the time left, so the backup gets the other half (my first version halved the time again for the backup, which then timed out too and a weaker third model answered). A timed-out call is charged its input cost only. Normal drafts are not affected: in the five final runs only 2 of 145 whole answers took longer than 145 s. Four tests cover it and fail on the old code. Re-run with the hanging draft model and real providers, the request succeeded in 281 s with the draft written by the backup, Nemotron Ultra, for $0.033.

**What was still missing.** The 300 s is shared by every step, so a hang in the understand step still took 150 s and left the draft model about 70 s, less than a slow normal draft. If every understand model ran out of time, the request failed. The understand step, which normally takes seconds, may now use at most a fifth of the request (60 s); a hang there leaves the draft about 118 s. If no understand model answers in time, the service searches with the scenario text alone rather than failing. If every draft model fails, the request still returns 504: without a draft there is no honest answer to give. Three pipeline tests run a hang in the understand step and in the draft step under the default settings and get a full answer; the first two fail on the previous code.


### 31. A costlier model was refused by the default cost cap, and `optimize` could pick it anyway

**What happened.** The default cap was $0.05 per request, with a $0.10 ceiling no request could raise. Before each call the gateway reserves the call's worst case, and the draft alone reserves about $0.15 with the Anthropic example in `models.yaml` ($3 / $15 per million tokens), so every request with it failed with 402. This was not only caution: repricing the tokens of the five final runs, a real answer with it costs about $0.11. `optimize` did not see the problem, because each trial ran with the whole search budget as its per-request cap, so it could choose a model the service then refused. A cap that paid for the draft but not its checks was a quieter fault: the support and open-question checks caught the refusal and the answer went out unchecked (2 open-question checks in the saved runs were skipped this way).

**What I did.** Left unset, the cap is now the most one answer can cost with the configured models: the dearest model of each step's chain, the largest prompt each step can build and every call made twice. That is $0.17 with the models in use and $0.64 with the Anthropic example on every step, and it is logged at startup; a number set in `.env` still fixes it, with a startup warning when it is too low for the models. A request whose cap cannot pay for the draft and both checks is refused before the draft, and every refusal names the setting to raise. `optimize` answers each trial under the cap the service would apply; a refused answer is a failed answer, not the end of the search, and a combination with any refusal is never selected, not even as the best effort (where a fully refused trial first won, because it had cost nothing). A check that is skipped for any other reason, such as a timeout, is now logged. 29 tests cover it, including answers from models priced up to $75 / $300 per million tokens under the shipped settings, and the size estimate for the largest draft prompt, which first undercounted the passage headers (up to 608 characters each, not 200).
