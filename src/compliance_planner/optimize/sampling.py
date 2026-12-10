"""Pilot scenario sampling and fallback chain construction for model optimization."""

from compliance_planner.evaluation import Scenario
from compliance_planner.optimize.types import TrialResult
from compliance_planner.pipeline import STEPS


def select_pilot_scenarios(scenarios: list[Scenario], sample_size: int) -> list[Scenario]:
    """Pick a balanced non-holdout subset across tags so search never tunes on holdout rows."""
    pool = [s for s in scenarios if "holdout" not in s.tags] or list(scenarios)
    if sample_size <= 0 or len(pool) <= sample_size:
        return pool

    by_tag: dict[str, list[Scenario]] = {}
    for s in pool:
        tag = s.tags[0] if s.tags else "general"
        by_tag.setdefault(tag, []).append(s)

    picked: list[Scenario] = []
    seen: set[str] = set()
    buckets = list(by_tag.values())
    idx = 0
    while len(picked) < sample_size and any(buckets):
        bucket = buckets[idx % len(buckets)]
        if bucket:
            item = bucket.pop(0)
            if item.id not in seen:
                picked.append(item)
                seen.add(item.id)
        else:
            buckets.pop(idx % len(buckets))
            continue
        idx += 1
    return picked


def build_fallbacks(
    selected: dict[str, str], ordered_ids: list[str], trials: list[TrialResult]
) -> dict[str, list[str]]:
    """Order remaining usable models per step by observed best quality, then lowest cost."""
    best_quality: dict[tuple[str, str], float] = {}
    for t in trials:
        for step, mid in t.steps.items():
            best_quality[(step, mid)] = max(best_quality.get((step, mid), -1.0), t.quality)

    cost_rank = {mid: i for i, mid in enumerate(ordered_ids)}
    out: dict[str, list[str]] = {}
    for step in STEPS:
        primary = selected[step]
        others = [m for m in ordered_ids if m != primary]
        others.sort(key=lambda m: (-best_quality.get((step, m), -1.0), cost_rank[m]))
        out[step] = others
    return out
