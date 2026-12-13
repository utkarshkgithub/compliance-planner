"""Average several benchmark runs, after checking they are comparable.

Runs are comparable when they used the same scenarios file, the same judge, the same model per
step, the same number of passages and the same rerank setting. Every table in the README and
the write-up is produced by this module from the run folders in reports/eval/.
"""

import collections
import csv
import json
import pathlib
import statistics

# (label, key in the end-to-end summary, digits)
METRICS = [
    ("Quality", "quality_unrounded", 3),
    ("Accuracy %", "accuracy_pct", 1),
    ("Accuracy, tuning scenarios %", "accuracy_tuning_set_pct", 1),
    ("Accuracy, held-out scenarios %", "accuracy_holdout_pct", 1),
    ("Hallucination rate %", "hallucination_rate_pct", 1),
    ("Citation recall %", "citation_recall_pct", 1),
    ("Key points whose passage reached the draft model %", "key_point_evidence_recall_pct", 1),
    ("Settled points raised as open questions", "settled_points_raised_as_open", 1),
    ("Open questions per answer, settled scenarios", "open_questions_per_answer_settled_scenarios", 2),
    ("Open questions per answer, unsettled scenarios", "open_questions_per_answer_unsettled_scenarios", 2),
    ("Open-question detection %", "open_question_detection_pct", 1),
    ("Cost per answer $", "cost_per_answer_usd", 4),
    ("Latency p50 s", "latency_p50_s", 0),
    ("Latency p95 s", "latency_p95_s", 0),
]


class NotComparable(ValueError):
    pass


def setup_of(summary: dict) -> dict:
    """What must be identical for two runs to be averaged."""
    rerank = summary.get("rerank") or {}
    return {
        "scenarios_sha256": summary.get("scenarios_sha256"),
        "scenarios": (summary.get("end_to_end") or {}).get("scenarios"),
        "judge_model": summary.get("judge_model"),
        "models": {step: chain[0] for step, chain in (summary.get("models_by_step") or {}).items()},
        "max_sources": rerank.get("max_sources"),
        "reranker": rerank.get("model"),
    }


def load_run(run_dir: pathlib.Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if "end_to_end" not in summary:
        raise NotComparable(f"{run_dir} has no end-to-end results")
    rows_file = run_dir / "end_to_end_rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return summary, rows


def summarize_runs(run_dirs: list[pathlib.Path]) -> dict:
    if not run_dirs:
        raise NotComparable("no runs given")
    runs = [load_run(d) for d in run_dirs]
    setups = [setup_of(s) for s, _ in runs]
    for d, setup in zip(run_dirs[1:], setups[1:]):
        differing = sorted(k for k in setup if setup[k] != setups[0][k])
        if differing:
            raise NotComparable(
                f"{d} differs from {run_dirs[0]} in {differing}: " + "; ".join(f"{k}: {setups[0][k]!r} vs {setup[k]!r}" for k in differing)
            )

    metrics = {}
    for label, key, digits in METRICS:
        values = [s["end_to_end"].get(key) for s, _ in runs]
        if any(v is None for v in values):
            continue
        metrics[label] = {
            "mean": round(statistics.mean(values), digits),
            "min": round(min(values), digits),
            "max": round(max(values), digits),
            "runs": [round(v, digits) for v in values],
        }
    step_costs = [s["end_to_end"].get("cost_by_step_usd") or {} for s, _ in runs]
    cost_by_step = {
        step: round(statistics.mean(c.get(step, 0.0) for c in step_costs), 6) for step in sorted({k for c in step_costs for k in c})
    }

    missed: collections.Counter[tuple[str, str]] = collections.Counter()
    not_retrieved: collections.Counter[tuple[str, str]] = collections.Counter()
    settled_open: collections.Counter[str] = collections.Counter()
    for _, rows in runs:
        for r in rows:
            for point in r["key_points_missed"]:
                missed[(r["id"], point)] += 1
            for point in r.get("missed_evidence_not_retrieved", []):
                not_retrieved[(r["id"], point)] += 1
            if r.get("settled_raised_as_open"):
                settled_open[r["id"]] += len(r["settled_raised_as_open"])
    return {
        "runs": [str(d) for d in run_dirs],
        "setup": setups[0],
        "failed": {str(d): s["end_to_end"]["failed"] for d, (s, _) in zip(run_dirs, runs) if s["end_to_end"].get("failed")},
        "metrics": metrics,
        "cost_by_step_usd": cost_by_step,
        "key_points_missed": [
            {"id": sid, "point": point, "runs_missed": n, "runs_not_retrieved": not_retrieved.get((sid, point), 0)}
            for (sid, point), n in sorted(missed.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "settled_raised_as_open_by_scenario": dict(sorted(settled_open.items())),
    }


def render(report: dict, min_missed: int = 1) -> str:
    n = len(report["runs"])
    setup = report["setup"]
    models = ", ".join(f"{step}: {model}" for step, model in setup["models"].items())
    lines = [
        f"{n} run(s), {setup['scenarios']} scenarios, judge {setup['judge_model']}, {models}, "
        f"{setup['max_sources']} passages, reranker {setup['reranker'] or 'off'}",
        f"scenarios file sha256 {setup['scenarios_sha256']}",
        "",
        "| Metric | Mean | Min | Max | Runs |",
        "|---|---|---|---|---|",
    ]
    for label, m in report["metrics"].items():
        lines.append(f"| {label} | {m['mean']} | {m['min']} | {m['max']} | {', '.join(str(v) for v in m['runs'])} |")
    if report["cost_by_step_usd"]:
        lines += ["", "Cost per answer by step: " + ", ".join(f"{k} ${v:.4f}" for k, v in report["cost_by_step_usd"].items())]
    for run, failed in report["failed"].items():
        lines.append(f"failed in {run}: {', '.join(failed)}")
    shown = [k for k in report["key_points_missed"] if k["runs_missed"] >= min_missed]
    if shown:
        lines += ["", f"Key points missed in at least {min_missed} of {n} run(s) (in brackets: runs where its passage was not retrieved):"]
        lines += [f"- {k['runs_missed']}/{n} ({k['runs_not_retrieved']}) {k['id']}: {k['point']}" for k in shown]
    if report["settled_raised_as_open_by_scenario"]:
        lines += ["", "Settled points raised as open questions, by scenario: "
                  + ", ".join(f"{k}: {v}" for k, v in report["settled_raised_as_open_by_scenario"].items())]
    return "\n".join(lines)


CSV_COLUMNS = [
    "run", "id", "tags", "accuracy", "key_point_coverage", "key_points_missed", "forbidden_stated",
    "final_claims", "unsupported_final_claims", "citation_recall", "open_questions",
    "settled_raised_as_open", "cost_usd", "latency_s", "error",
]


def write_csv(runs: list[tuple[str, list[dict]]], path: pathlib.Path) -> None:
    """One row per scenario per run: the numbers each run's summary is computed from."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for run, rows in runs:
            for r in rows:
                w.writerow({
                    "run": run,
                    "id": r["id"],
                    "tags": " ".join(r.get("tags") or []),
                    "accuracy": r.get("accuracy"),
                    "key_point_coverage": r.get("key_point_coverage"),
                    "key_points_missed": len(r.get("key_points_missed") or []),
                    "forbidden_stated": len(r.get("forbidden_stated") or []),
                    "final_claims": r.get("final_claims"),
                    "unsupported_final_claims": r.get("unsupported_final_claims"),
                    "citation_recall": r.get("citation_recall"),
                    "open_questions": r.get("open_questions"),
                    "settled_raised_as_open": len(r.get("settled_raised_as_open") or []),
                    "cost_usd": r.get("cost_usd"),
                    "latency_s": round(r["latency_ms"] / 1000, 1) if r.get("latency_ms") is not None else None,
                    "error": r.get("error") or "",
                })
