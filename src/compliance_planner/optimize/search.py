from collections.abc import Awaitable, Callable

from compliance_planner.evaluation import Scenario, evaluate_end_to_end
from compliance_planner.index import Index
from compliance_planner.llm import LLMClient, ModelConfig
from compliance_planner.llm.budget import BudgetExceeded, CostMeter
from compliance_planner.llm.gateway import Gateway, RetryPolicy
from compliance_planner.optimize.reports import to_trial
from compliance_planner.optimize.sampling import build_fallbacks, select_pilot_scenarios
from compliance_planner.optimize.types import (
    OptimizeOutcome,
    TrialResult,
    blended_cost,
    rank_best_effort_key,
    rank_passing_key,
)
from compliance_planner.pipeline import STEPS, Planner
from compliance_planner.precedence import Manifest


async def optimize_models(
    *,
    models: list[ModelConfig],
    judge: ModelConfig,
    scenarios: list[Scenario],
    min_quality: float,
    budget_usd: float,
    evaluate_fn: Callable[[dict[str, str], list[Scenario], str], Awaitable[TrialResult]] | None = None,
    index: Index | None = None,
    manifest: Manifest | None = None,
    llm: LLMClient | None = None,
    policy: RetryPolicy = RetryPolicy(),
    request_timeout_s: float = 300.0,
    request_cap: Callable[[Planner], float] | None = None,
    sample_size: int = 6,
    concurrency: int = 4,
    exclude_ids: set[str] | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
) -> OptimizeOutcome:
    """Search per-step model combinations under `budget_usd` and pick the cheapest hitting `min_quality`.

    `request_cap` gives the per-request cost cap the service would apply to a trial's planner. Each trial
    answers under it, so a combination the service would refuse cannot pass (default: no per-request cap
    beyond the search budget)."""
    if budget_usd <= 0:
        raise ValueError(f"budget_usd must be > 0, got {budget_usd}")
    if not 0.0 <= min_quality <= 1.0:
        raise ValueError(f"min_quality must be in [0, 1], got {min_quality}")
    scenarios = [s for s in scenarios if "holdout" not in s.tags]
    if not scenarios:
        raise ValueError("no non-holdout scenarios to tune on")

    excluded = set(exclude_ids or ())
    candidates = [m for m in models if Gateway.usable(m) and m.id not in excluded]
    if not candidates:
        raise ValueError("no usable candidate models found (check API keys and --exclude)")

    ordered = sorted(candidates, key=lambda m: (blended_cost(m), candidates.index(m)))
    ordered_ids = [m.id for m in ordered]
    model_map = {m.id: m for m in models}
    meter = CostMeter(total_budget_usd=budget_usd)

    async def _default_eval(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult:
        assert index is not None and manifest is not None and llm is not None
        # Each trial measures exact step assignments without hidden fallback into other tiers.
        chains = {s: [steps[s]] for s in STEPS}
        gateway = Gateway(model_map, chains, llm, meter, policy)
        planner = Planner(index, manifest, gateway, cache=None, request_timeout_s=request_timeout_s, answer_checks=True)
        spent_before = meter.spent_usd
        report = await evaluate_end_to_end(
            planner,
            llm,
            judge,
            manifest,
            subset,
            max_cost_usd=request_cap(planner) if request_cap else budget_usd,
            concurrency=concurrency,
            meter=meter,
            stop_on_budget=True,
        )
        return to_trial(stage, steps, report, min_quality, meter.spent_usd - spent_before)

    runner = evaluate_fn or _default_eval
    pilot = select_pilot_scenarios(scenarios, sample_size)
    use_pilot = sample_size > 0 and len(pilot) < len(scenarios)

    trials: list[TrialResult] = []
    seen: dict[tuple[str, tuple[str, str, str]], TrialResult] = {}
    budget_exhausted = False

    async def run_trial(steps: dict[str, str], subset: list[Scenario], stage: str) -> TrialResult | None:
        nonlocal budget_exhausted
        key = (stage, (steps["decompose"], steps["plan"], steps["verify"]))
        if key in seen:
            return seen[key]
        if meter.remaining_usd <= 0:
            budget_exhausted = True
            return None
        try:
            res = await runner(dict(steps), subset, stage)
        except BudgetExceeded:
            budget_exhausted = True
            return None
        seen[key] = res
        trials.append(res)
        if on_trial:
            on_trial(res)
        return res

    # ---- Stage 1: pilot search (cheapest baseline + binary search on `plan`) --------------------
    search_subset = pilot if use_pilot else scenarios
    search_stage = "pilot" if use_pilot else "full"

    cheapest_id = ordered_ids[0]
    base_combo = {"decompose": cheapest_id, "plan": cheapest_id, "verify": cheapest_id}
    base_res = await run_trial(base_combo, search_subset, search_stage)

    if base_res is not None and not base_res.passed and len(ordered_ids) > 1 and not budget_exhausted:
        lo, hi = 1, len(ordered_ids) - 1
        while lo <= hi and not budget_exhausted:
            mid = (lo + hi) // 2
            cand = {"decompose": cheapest_id, "plan": ordered_ids[mid], "verify": cheapest_id}
            res = await run_trial(cand, search_subset, search_stage)
            if res is None:
                break
            if res.passed:
                hi = mid - 1
            else:
                lo = mid + 1

        # Verify no cheaper `plan` tier was skipped if quality vs. price is non-monotonic.
        passing_plan_idxs = [
            ordered_ids.index(t.steps["plan"])
            for t in trials
            if t.stage == search_stage and t.passed and t.steps["decompose"] == cheapest_id and t.steps["verify"] == cheapest_id
        ]
        if passing_plan_idxs and not budget_exhausted:
            best_idx = min(passing_plan_idxs)
            for idx in range(1, best_idx):
                if budget_exhausted:
                    break
                await run_trial({"decompose": cheapest_id, "plan": ordered_ids[idx], "verify": cheapest_id}, search_subset, search_stage)

    # ---- Stage 2: coordinate refinement on lightweight steps (`decompose`, `verify`) -------------
    stage_trials = [t for t in trials if t.stage == search_stage]
    passing_stage = [t for t in stage_trials if t.passed]
    anchor = (
        min(passing_stage, key=rank_passing_key)
        if passing_stage
        else (min(stage_trials, key=rank_best_effort_key) if stage_trials else None)
    )

    if anchor is not None and not anchor.passed and not budget_exhausted:
        for step in ("decompose", "verify"):
            cur_idx = ordered_ids.index(anchor.steps[step])
            for idx in range(cur_idx + 1, len(ordered_ids)):
                if budget_exhausted:
                    break
                cand = dict(anchor.steps)
                cand[step] = ordered_ids[idx]
                res = await run_trial(cand, search_subset, search_stage)
                if res is not None and res.passed:
                    anchor = res
                    break

    # ---- Stage 3: confirm top candidates on full eval set ----------------------------------------
    if use_pilot and not budget_exhausted:
        pilot_trials = [t for t in trials if t.stage == "pilot"]
        pilot_passing = sorted((t for t in pilot_trials if t.passed), key=rank_passing_key)
        confirmed = False
        if pilot_passing:
            for cand in pilot_passing:
                if budget_exhausted:
                    break
                full_res = await run_trial(cand.steps, scenarios, "full")
                if full_res is not None and full_res.passed:
                    confirmed = True
                    break
        elif pilot_trials:
            for cand in sorted(pilot_trials, key=rank_best_effort_key)[:2]:
                if budget_exhausted:
                    break
                full_res = await run_trial(cand.steps, scenarios, "full")
                if full_res is not None and full_res.passed:
                    confirmed = True
                    break

        # If pilot finalists fell short on the full set, escalate `plan` (then light steps) upward,
        # skipping `plan` models that already scored far worse on pilot (e.g. provider 413/timeout).
        if not confirmed and not budget_exhausted:
            full_trials_so_far = [t for t in trials if t.stage == "full"]
            best_full = min(full_trials_so_far, key=rank_best_effort_key) if full_trials_so_far else None
            if best_full is not None:
                pilot_best_plan = max(
                    (t.quality for t in pilot_trials if t.steps["plan"] == best_full.steps["plan"]),
                    default=best_full.quality,
                )
                poor_plan_models = {
                    t.steps["plan"]
                    for t in pilot_trials
                    if t.steps["plan"] != best_full.steps["plan"] and t.quality < pilot_best_plan * 0.5
                }
                for step in ("plan", "decompose", "verify"):
                    cur_idx = ordered_ids.index(best_full.steps[step])
                    for idx in range(cur_idx + 1, len(ordered_ids)):
                        if budget_exhausted:
                            break
                        if step == "plan" and ordered_ids[idx] in poor_plan_models:
                            continue
                        cand_steps = dict(best_full.steps)
                        cand_steps[step] = ordered_ids[idx]
                        full_res = await run_trial(cand_steps, scenarios, "full")
                        if full_res is not None and full_res.passed:
                            confirmed = True
                            break
                    if confirmed or budget_exhausted:
                        break

    # Only a pass on the full eval set meets the bar. A pilot pass is a few scenarios: it can be the
    # best effort when the budget ran out before confirmation, but it is never reported as passing.
    full_trials = [t for t in trials if t.stage == "full"]
    full_passing = [t for t in full_trials if t.passed]
    pilot_passing_only = [t for t in trials if t.passed and t.stage != "full"]

    if full_passing:
        winner: TrialResult | None = min(full_passing, key=rank_passing_key)
    elif full_trials:
        winner = min(full_trials, key=rank_best_effort_key)
    elif pilot_passing_only:
        winner = min(pilot_passing_only, key=rank_passing_key)
    elif trials:
        winner = min(trials, key=rank_best_effort_key)
    else:
        winner = None

    selected_steps = dict(winner.steps) if winner else dict(base_combo)
    fallbacks = build_fallbacks(selected_steps, ordered_ids, trials)
    return OptimizeOutcome(
        selected_steps=selected_steps,
        fallbacks=fallbacks,
        winner=winner,
        met_min_quality=bool(winner and winner.passed and winner.stage == "full"),
        total_search_cost_usd=round(meter.spent_usd, 6),
        budget_exhausted=budget_exhausted,
        trials=trials,
    )
