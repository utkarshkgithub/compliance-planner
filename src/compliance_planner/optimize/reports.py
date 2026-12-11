"""Report conversion and YAML/CSV persistence for `optimize` outputs."""

import csv
import datetime as dt
import pathlib

import yaml

from compliance_planner.optimize.types import OptimizeOutcome, TrialResult
from compliance_planner.pipeline import STEPS

CSV_COLUMNS = [
    "stage",
    "understand",
    "draft",
    "verify",
    "quality",
    "accuracy",
    "hallucination_rate",
    "cost_per_answer_usd",
    "p50_ms",
    "p95_ms",
    "scenarios_run",
    "search_cost_usd",
    "passed",
    "selected",
]


def to_trial(
    stage: str,
    steps: dict[str, str],
    report: dict,
    min_quality: float,
    search_cost_usd: float,
) -> TrialResult:
    """Convert an `evaluate_end_to_end` report dict into a `TrialResult`."""
    summary = report["summary"]
    rows = [r for r in report["rows"] if r.get("error") is None]
    halluc_pct = summary.get("hallucination_rate_pct")
    p50_s = summary.get("latency_p50_s") or 0.0
    p95_s = summary.get("latency_p95_s") or 0.0
    quality = float(summary.get("quality") or 0.0)
    accuracy = round(float(summary.get("accuracy_pct") or 0.0) / 100.0, 4)
    halluc = round(float(halluc_pct) / 100.0, 4) if halluc_pct is not None else 0.0
    cost_per_answer = float(summary.get("cost_per_answer_usd") or 0.0)
    return TrialResult(
        stage=stage,
        steps=dict(steps),
        quality=quality,
        accuracy=accuracy,
        hallucination_rate=halluc,
        cost_per_answer_usd=cost_per_answer,
        p50_ms=int(round(p50_s * 1000)),
        p95_ms=int(round(p95_s * 1000)),
        scenarios_run=len(rows) if rows else len(report["rows"]),
        search_cost_usd=round(search_cost_usd, 6),
        passed=quality >= min_quality,
    )


def write_selected_yaml(
    path: pathlib.Path, outcome: OptimizeOutcome, min_quality: float, judge_model: str | None = None
) -> None:
    """Persist the chosen per-step models, fallback chains, and winner metrics to YAML.

    The judge is recorded with the metrics: a quality score means nothing without the model that gave it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    alias = {"decompose": "understand", "plan": "draft", "verify": "verify"}
    payload: dict = {
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_quality": min_quality,
        "met_min_quality": outcome.met_min_quality,
        "steps": {alias[s]: outcome.selected_steps[s] for s in STEPS},
        "fallbacks": {alias[s]: outcome.fallbacks[s] for s in STEPS},
    }
    if outcome.winner is not None:
        w = outcome.winner
        payload["metrics"] = {
            "judge_model": judge_model,
            "stage": w.stage,
            "quality": w.quality,
            "accuracy": w.accuracy,
            "hallucination_rate": w.hallucination_rate,
            "cost_per_answer_usd": w.cost_per_answer_usd,
            "p50_ms": w.p50_ms,
            "p95_ms": w.p95_ms,
        }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_optimize_csv(path: pathlib.Path, outcome: OptimizeOutcome) -> None:
    """Write every evaluated trial and mark the selected combination in CSV format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    winner_key = (outcome.winner.stage, outcome.winner.combo_key()) if outcome.winner else None
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for t in outcome.trials:
            writer.writerow(
                {
                    "stage": t.stage,
                    "understand": t.steps["decompose"],
                    "draft": t.steps["plan"],
                    "verify": t.steps["verify"],
                    "quality": t.quality,
                    "accuracy": t.accuracy,
                    "hallucination_rate": t.hallucination_rate,
                    "cost_per_answer_usd": t.cost_per_answer_usd,
                    "p50_ms": t.p50_ms,
                    "p95_ms": t.p95_ms,
                    "scenarios_run": t.scenarios_run,
                    "search_cost_usd": t.search_cost_usd,
                    "passed": t.passed,
                    "selected": winner_key == (t.stage, t.combo_key()),
                }
            )
