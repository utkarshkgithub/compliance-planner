"""Measure the LLM judge against a person: sample its key-point verdicts, label them blind, compare.

`judge-sample` takes a finished eval run and writes three files to a folder:
  worksheet.md  each sampled item: scenario, key point and the full answer, to read
  labels.csv    one row per item with an empty `human_covered` column (yes / no) to fill in
  key.json      the judge's verdicts, kept apart so the person labelling is not anchored by them
`judge-agreement` reads the filled labels.csv and key.json and reports agreement and Cohen's kappa.
"""

import csv
import json
import pathlib
import random

from compliance_planner.evaluation import _render_answer, load_scenarios
from compliance_planner.schemas import PlanResponse

_YES = {"yes", "y", "1", "true", "covered"}
_NO = {"no", "n", "0", "false", "missed", "not covered"}


def sample_verdicts(report_dir: pathlib.Path, scenarios_path: pathlib.Path, n: int, seed: int = 7) -> list[dict]:
    """Up to n key-point verdicts from a run, half judged covered and half missed where possible."""
    scenarios = {s.id: s for s in load_scenarios(scenarios_path)}
    items = []
    for line in (report_dir / "end_to_end_rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("error") or "answer" not in row or row["id"] not in scenarios:
            continue
        s = scenarios[row["id"]]
        missed = set(row["key_points_missed"])
        for kp in s.key_points:
            items.append({"scenario_id": s.id, "scenario": s.scenario, "key_point": kp["point"],
                          "answer": row["answer"], "judge_covered": kp["point"] not in missed})
    rng = random.Random(seed)
    covered = [i for i in items if i["judge_covered"]]
    missed = [i for i in items if not i["judge_covered"]]
    rng.shuffle(covered)
    rng.shuffle(missed)
    take_missed = min(len(missed), max(n // 2, n - len(covered)))
    picked = missed[:take_missed] + covered[: n - take_missed]
    rng.shuffle(picked)
    return picked


def write_worksheet(items: list[dict], out_dir: pathlib.Path, source: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Judge check: {len(items)} key points from `{source}`", "",
             "For each item, read the answer and decide: does it state the key point? The same meaning is",
             "enough; a vague, partial or contradicting statement is not. Write `yes` or `no` in the",
             "`human_covered` column of labels.csv. Do not open key.json until you are done.", ""]
    for n, it in enumerate(items, start=1):
        answer = _render_answer(PlanResponse.model_validate(it["answer"]))
        lines += [f"## Item {n} ({it['scenario_id']})", "", f"**Scenario.** {it['scenario']}", "",
                  f"**Key point.** {it['key_point']}", "", "```", answer, "```", ""]
    (out_dir / "worksheet.md").write_text("\n".join(lines), encoding="utf-8")
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "scenario_id", "key_point", "human_covered", "note"])
        for n, it in enumerate(items, start=1):
            w.writerow([n, it["scenario_id"], it["key_point"], "", ""])
    key = {"source": str(source), "judge_covered": {str(n): it["judge_covered"] for n, it in enumerate(items, start=1)}}
    (out_dir / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")


def _label(value: str, item: str) -> bool:
    v = value.strip().lower()
    if v in _YES:
        return True
    if v in _NO:
        return False
    raise ValueError(f"item {item}: human_covered must be yes or no, got {value!r}")


def agreement(out_dir: pathlib.Path) -> dict:
    """Agreement between the person's labels and the judge's verdicts; every item must be labelled."""
    key = json.loads((out_dir / "key.json").read_text(encoding="utf-8"))["judge_covered"]
    with (out_dir / "labels.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unlabelled = [r["item"] for r in rows if not r["human_covered"].strip()]
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} items still unlabelled: {', '.join(unlabelled)}")
    pairs = [(_label(r["human_covered"], r["item"]), key[r["item"]]) for r in rows]
    n = len(pairs)
    both_yes = sum(1 for h, j in pairs if h and j)
    both_no = sum(1 for h, j in pairs if not h and not j)
    judge_yes_human_no = sum(1 for h, j in pairs if j and not h)  # judge too lenient
    judge_no_human_yes = sum(1 for h, j in pairs if h and not j)  # judge too strict
    observed = (both_yes + both_no) / n
    p_h, p_j = sum(h for h, _ in pairs) / n, sum(j for _, j in pairs) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "items": n,
        "agreement_pct": round(100 * observed, 1),
        "cohens_kappa": round(kappa, 2),
        "judge_covered_human_missed": judge_yes_human_no,
        "judge_missed_human_covered": judge_no_human_yes,
        "disagreements": [r["item"] for (h, j), r in zip(pairs, rows) if h != j],
    }
