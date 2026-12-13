"""Command line: `python -m compliance_planner.cli ingest` and `... ask "<scenario>"`."""

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import logging
import os
import pathlib
import sys
import time

from compliance_planner.config import load_settings
from compliance_planner.index import Index, build_index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config
from compliance_planner.pipeline import dump_result
from compliance_planner.precedence import load_manifest
from compliance_planner.service import build_planner, effective_cap, retry_policy


def resolve_judge(arg: str | None, model_ids: list[str], models_path: pathlib.Path) -> str:
    """The judge must be named explicitly: a silent default would be the first (cheapest) model,
    grading answers it helped write, and runs judged by different models are not comparable."""
    judge_id = arg or os.getenv("JUDGE_MODEL_ID")
    if not judge_id:
        raise SystemExit("no judge model: set JUDGE_MODEL_ID or pass --judge <model id from models.yaml>")
    if judge_id not in model_ids:
        raise SystemExit(f"judge model {judge_id!r} is not in {models_path} ({sorted(model_ids)})")
    return judge_id


def cmd_ingest(_args: argparse.Namespace) -> None:
    s = load_settings()
    manifest = load_manifest(s.manifest_path)
    embedder = ClauseEmbedder(s.embedding_model, cache_dir=s.fastembed_cache_path)
    started = time.perf_counter()
    chunks = build_index(s.documents_dir, s.index_dir, manifest, embedder)
    per_doc = Counter(c.doc for c in chunks)
    for doc in sorted(manifest.docs):
        flag = "" if manifest.in_force(doc) else "  (superseded: excluded from search)"
        print(f"{per_doc.get(doc, 0):5d}  {doc}{flag}")
    print(f"{len(chunks)} chunks -> {s.index_dir} in {time.perf_counter() - started:.0f}s")


def cmd_ask(args: argparse.Namespace) -> None:
    s = load_settings()

    async def go():
        async with LLMClient() as llm:
            planner = build_planner(s, llm)
            return await planner.run(args.scenario, effective_cap(s, args.max_cost_usd, planner.answer_cost_bound))

    result = asyncio.run(go())
    if args.show_sources:
        for i, c in enumerate(result.sources, start=1):
            print(f"[S{i}] {c.doc} p{c.page} {c.section}")
        print()
    print(dump_result(result))
    if result.dropped:
        print(f"\n# {len(result.dropped)} claim(s)/citation(s) removed by verification:")
        print(json.dumps(result.dropped, indent=2, ensure_ascii=False))


def cmd_eval(args: argparse.Namespace) -> None:
    from compliance_planner import evaluation as ev

    s = load_settings()
    models = {m.id: m for m in load_models_config(s.models_config_path)}
    judge_id = None if args.retrieval_only else resolve_judge(args.judge, list(models), s.models_config_path)
    manifest = load_manifest(s.manifest_path, as_of_date=s.as_of_date)
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")) if args.ids else None)
    if not scenarios:
        raise SystemExit(f"no scenarios match --ids {args.ids!r} in {args.scenarios}")
    if args.resume:
        out = pathlib.Path(args.resume)
    else:
        out = ev.run_dir(pathlib.Path("reports/eval"), args.label + ("-retrieval" if args.retrieval_only else ""))
    partial = out / "end_to_end_rows.partial.jsonl"  # one line per finished scenario, so a stopped run can resume
    done_rows = [json.loads(l) for l in partial.read_text().splitlines() if l.strip()] if partial.exists() else []
    wanted = {sc.id for sc in scenarios}
    done_rows = [r for r in done_rows if r["error"] is None and r["id"] in wanted]  # failed scenarios are tried again
    judge_file = out / "judge_model.txt"
    if judge_id and done_rows and judge_file.exists() and judge_file.read_text().strip() != judge_id:
        raise SystemExit(f"{out} was judged by {judge_file.read_text().strip()}; resume it with the same judge")
    if judge_id:
        judge_file.write_text(judge_id)

    async def go() -> dict:
        async with LLMClient() as llm:
            planner = build_planner(s, llm, use_cache=False)  # every scenario must really run
            queries = await ev.queries_for(planner, scenarios, pathlib.Path("data/eval/queries.json"))
            report = {"label": args.label, "retrieval": await ev.evaluate_retrieval(planner, scenarios, queries)}
            report["models_by_step"] = planner.chains
            # What a run must share with another to be averaged with it (see eval-summary).
            report["scenarios_sha256"] = hashlib.sha256(pathlib.Path(args.scenarios).read_bytes()).hexdigest()
            report["git_commit"] = _git_commit()
            if not args.retrieval_only:

                done = len(done_rows)

                def progress(row: dict) -> None:
                    nonlocal done
                    done += 1
                    with partial.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"  [{done}/{len(scenarios)}] {row['id']} coverage={row['key_point_coverage']:.2f} "
                          f"latency={row['latency_ms'] / 1000:.0f}s"
                          + (f" FAILED {row['error']}" if row.get('error') else ""), flush=True)

                before = dict(planner.rerank_stats)
                report["end_to_end"] = await ev.evaluate_end_to_end(
                    planner, llm, models[judge_id], manifest, scenarios, effective_cap(s, None, planner.answer_cost_bound), on_row=progress,
                    done_rows=done_rows,
                )
                report["judge_model"] = judge_id
                report["rerank"] = {
                    "model": s.rerank_model if planner.rerank_stats != before or before["reranked"] else None,
                    "max_sources": s.max_sources,
                    **{k: planner.rerank_stats[k] - before[k] for k in before},
                }
            return report

    report = asyncio.run(go())
    for stage in ("retrieval", "end_to_end"):
        if stage in report:
            with (out / f"{stage}_rows.jsonl").open("w", encoding="utf-8") as f:
                for row in report[stage]["rows"]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {k: (v["summary"] if isinstance(v, dict) and "summary" in v else v) for k, v in report.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if "end_to_end" in report:
        from compliance_planner import eval_summary

        # Per-scenario rows of the latest run, at the path the assignment guide names.
        eval_summary.write_csv([(out.name, report["end_to_end"]["rows"])], pathlib.Path("reports/eval.csv"))
    print(json.dumps(summary, indent=2))
    print(f"report: {out}" + (" (rows also in reports/eval.csv)" if "end_to_end" in report else ""))


def _git_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def cmd_eval_summary(args: argparse.Namespace) -> None:
    from compliance_planner import eval_summary

    try:
        report = eval_summary.summarize_runs([pathlib.Path(r) for r in args.runs])
    except eval_summary.NotComparable as exc:
        raise SystemExit(f"runs cannot be averaged: {exc}") from exc
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else eval_summary.render(report, args.min_missed))
    if args.csv:
        eval_summary.write_csv([(pathlib.Path(r).name, eval_summary.load_run(pathlib.Path(r))[1]) for r in args.runs], pathlib.Path(args.csv))


def cmd_cache_bench(args: argparse.Namespace) -> None:
    from compliance_planner import evaluation as ev

    s = load_settings()
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")))
    (burst,) = ev.load_scenarios(pathlib.Path(args.scenarios), {args.burst_id})
    out = ev.run_dir(pathlib.Path("reports/eval"), args.label + "-cache")

    async def go() -> dict:
        async with LLMClient() as llm:
            planner = build_planner(s, llm, use_cache=True)
            return await ev.evaluate_cache(planner, scenarios, burst, args.concurrency, effective_cap(s, None, planner.answer_cost_bound))

    report = asyncio.run(go())
    report["summary"]["model"] = s.model_id
    with (out / "cache_rows.jsonl").open("w", encoding="utf-8") as f:
        for row in report["rows"]:
            f.write(json.dumps(row) + "\n")
    (out / "summary.json").write_text(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {out}")


def cmd_load_bench(args: argparse.Namespace) -> None:
    import dataclasses

    from compliance_planner import evaluation as ev
    from compliance_planner.llm.budget import CostMeter
    from compliance_planner.llm.gateway import Gateway

    s = load_settings()
    models = {m.id: m for m in load_models_config(s.models_config_path)}
    chain = [args.primary, *args.fallback]
    if args.primary_timeout_s:  # force real timeouts on the primary to exercise fallback
        models[args.primary] = dataclasses.replace(models[args.primary], timeout_s=args.primary_timeout_s)
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")) if args.ids else None)
    out = ev.run_dir(pathlib.Path("reports/eval"), args.label + "-load")

    policy = retry_policy(s)
    if args.rate_limit_max_wait_s is not None:
        policy = dataclasses.replace(policy, rate_limit_max_wait_s=args.rate_limit_max_wait_s)
    settings = dataclasses.replace(s, request_timeout_s=args.request_timeout_s) if args.request_timeout_s else s

    async def go() -> dict:
        async with LLMClient() as llm:
            gateway = Gateway(models, {step: chain for step in ("decompose", "plan", "verify")}, llm, CostMeter(s.total_budget_usd), policy)
            planner = build_planner(settings, llm, use_cache=False, gateway=gateway)
            return await ev.evaluate_load(planner, gateway, scenarios, args.concurrency, effective_cap(s, None, planner.answer_cost_bound))

    report = asyncio.run(go())
    report["summary"]["primary_timeout_s"] = args.primary_timeout_s
    report["summary"]["rate_limit_max_wait_s"] = policy.rate_limit_max_wait_s
    report["summary"]["request_timeout_s"] = settings.request_timeout_s
    with (out / "load_rows.jsonl").open("w", encoding="utf-8") as f:
        for row in report["rows"]:
            f.write(json.dumps(row) + "\n")
    (out / "summary.json").write_text(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {out}")


def cmd_optimize(args: argparse.Namespace) -> None:
    from compliance_planner import evaluation as ev
    from compliance_planner.optimize import optimize_models, write_optimize_csv, write_selected_yaml

    s = load_settings()
    manifest = load_manifest(s.manifest_path, as_of_date=s.as_of_date)
    if not (s.index_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no index at {s.index_dir}; run `python -m compliance_planner.cli ingest`")
    embedder = ClauseEmbedder(s.embedding_model, cache_dir=s.fastembed_cache_path)
    index = Index.load(s.index_dir, embedder, manifest)
    scenarios = ev.load_scenarios(pathlib.Path(args.eval), set(args.ids.split(",")) if args.ids else None)

    models = load_models_config(s.models_config_path)
    by_id = {m.id: m for m in models}
    judge_id = resolve_judge(args.judge, list(by_id), s.models_config_path)
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()} if args.exclude else set()
    if any(m.id not in exclude | {judge_id} for m in models):
        exclude.add(judge_id)  # the judge does not grade its own answers, unless it is the only model

    def on_trial(trial) -> None:
        status = "PASS" if trial.passed else "FAIL"
        print(
            f"  [{trial.stage:5s}] {status} understand={trial.steps['decompose']} draft={trial.steps['plan']} "
            f"verify={trial.steps['verify']} quality={trial.quality:.3f} "
            f"cost/ans=${trial.cost_per_answer_usd:.4f} p50={trial.p50_ms}ms "
            f"(spent=${trial.search_cost_usd:.4f}, n={trial.scenarios_run})",
            flush=True,
        )

    async def go():
        async with LLMClient() as llm:
            return await optimize_models(
                models=models,
                judge=by_id[judge_id],
                scenarios=scenarios,
                min_quality=args.min_quality,
                budget_usd=args.budget_usd,
                index=index,
                manifest=manifest,
                llm=llm,
                policy=retry_policy(s),
                request_timeout_s=s.request_timeout_s,
                request_cap=lambda planner: effective_cap(s, None, planner.answer_cost_bound),
                sample_size=args.sample_size,
                concurrency=args.concurrency,
                exclude_ids=exclude,
                on_trial=on_trial,
            )

    outcome = asyncio.run(go())
    selected_path = pathlib.Path(args.selected_out) if args.selected_out else s.selected_config_path
    report_path = pathlib.Path(args.report_out)
    write_selected_yaml(selected_path, outcome, args.min_quality, judge_model=judge_id)
    write_optimize_csv(report_path, outcome)

    print(
        json.dumps(
            {
                "judge_model": judge_id,
                "selected_steps": outcome.selected_steps,
                "fallbacks": outcome.fallbacks,
                "met_min_quality": outcome.met_min_quality,
                "budget_exhausted": outcome.budget_exhausted,
                "total_search_cost_usd": outcome.total_search_cost_usd,
                "selected_config": str(selected_path),
                "report": str(report_path),
            },
            indent=2,
        )
    )
    if not outcome.met_min_quality:
        logging.getLogger(__name__).warning(
            "no combination reached min_quality=%.3f; wrote best effort to %s", args.min_quality, selected_path
        )


def cmd_judge_sample(args: argparse.Namespace) -> None:
    from compliance_planner import judge_check

    report = pathlib.Path(args.report)
    items = judge_check.sample_verdicts(report, pathlib.Path(args.scenarios), args.n, args.seed)
    if not items:
        raise SystemExit(f"no judged key points in {report}")
    out = pathlib.Path(args.out)
    judge_check.write_worksheet(items, out, report)
    print(f"{len(items)} items ({sum(not i['judge_covered'] for i in items)} judged missed) -> {out}/worksheet.md; "
          f"fill {out}/labels.csv, then run judge-agreement --dir {out}")


def cmd_judge_agreement(args: argparse.Namespace) -> None:
    from compliance_planner import judge_check

    result = judge_check.agreement(pathlib.Path(args.dir))
    (pathlib.Path(args.dir) / "agreement.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="compliance-planner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="extract, chunk and embed documents into the local index").set_defaults(
        func=cmd_ingest
    )
    ask = sub.add_parser("ask", help="produce a compliance plan for a scenario")
    ask.add_argument("scenario")
    ask.add_argument("--max-cost-usd", type=float, default=None)
    ask.add_argument("--show-sources", action="store_true")
    ask.set_defaults(func=cmd_ask)
    ev = sub.add_parser("eval", help="benchmark against eval/scenarios.jsonl")
    ev.add_argument("--scenarios", default="eval/scenarios.jsonl")
    ev.add_argument("--ids", help="comma-separated scenario ids, e.g. s01,s03")
    ev.add_argument("--label", default="run", help="name for the report directory")
    ev.add_argument("--retrieval-only", action="store_true", help="only score retrieval (no answer generation)")
    ev.add_argument("--resume", metavar="REPORT_DIR", help="continue a stopped run in this report directory")
    ev.add_argument("--judge", default=None, help="judge model id from models.yaml (default: JUDGE_MODEL_ID)")
    ev.set_defaults(func=cmd_eval)
    es = sub.add_parser("eval-summary", help="average comparable eval runs (same scenarios, judge, models and passages)")
    es.add_argument("runs", nargs="+", help="eval report directories (reports/eval/<run>)")
    es.add_argument("--min-missed", type=int, default=2, help="list key points missed in at least this many runs")
    es.add_argument("--json", action="store_true", help="print the full report as JSON")
    es.add_argument("--csv", default=None, help="also write one row per scenario per run to this CSV file")
    es.set_defaults(func=cmd_eval_summary)

    cb = sub.add_parser("cache-bench", help="measure the response cache with real pipeline runs")
    cb.add_argument("--scenarios", default="eval/scenarios.jsonl")
    cb.add_argument("--ids", default="s03,s09,s11,s12,s19", help="scenarios for the cold/warm passes")
    cb.add_argument("--burst-id", default="s20", help="scenario sent as one burst of identical concurrent requests")
    cb.add_argument("--concurrency", type=int, default=25)
    cb.add_argument("--label", default="run")
    cb.set_defaults(func=cmd_cache_bench)
    lb = sub.add_parser("load-bench", help="parallel requests through the real pipeline and gateway")
    lb.add_argument("--scenarios", default="eval/scenarios.jsonl")
    lb.add_argument("--ids", default=None, help="scenario ids to cycle through (default: all)")
    lb.add_argument("--concurrency", type=int, default=25)
    lb.add_argument("--primary", required=True, help="model id tried first for every step")
    lb.add_argument("--fallback", nargs="*", default=[], help="fallback model ids, in order")
    lb.add_argument("--primary-timeout-s", type=float, default=None, help="override the primary's timeout")
    lb.add_argument("--rate-limit-max-wait-s", type=float, default=None, help="override RATE_LIMIT_MAX_WAIT_S")
    lb.add_argument("--request-timeout-s", type=float, default=None, help="override REQUEST_TIMEOUT_S")
    lb.add_argument("--label", default="run")
    lb.set_defaults(func=cmd_load_bench)
    js = sub.add_parser("judge-sample", help="sample the judge's key-point verdicts from a run for blind human labelling")
    js.add_argument("--report", required=True, help="eval report directory (reports/eval/<run>)")
    js.add_argument("--scenarios", default="eval/scenarios.jsonl")
    js.add_argument("--n", type=int, default=20, help="number of key points to sample (half judged missed)")
    js.add_argument("--seed", type=int, default=7)
    js.add_argument("--out", default="eval/judge-check", help="folder for worksheet.md, labels.csv and key.json")
    js.set_defaults(func=cmd_judge_sample)
    ja = sub.add_parser("judge-agreement", help="compare filled human labels with the judge's verdicts")
    ja.add_argument("--dir", default="eval/judge-check")
    ja.set_defaults(func=cmd_judge_agreement)
    opt = sub.add_parser("optimize", help="search per-step models under a budget and write config/selected.yaml")
    opt.add_argument("--eval", default="eval/scenarios.jsonl", help="path to evaluation scenarios")
    opt.add_argument("--ids", default=None, help="optional comma-separated scenario ids")
    opt.add_argument("--min-quality", type=float, default=0.8, help="minimum required quality score")
    opt.add_argument("--budget-usd", type=float, default=5.0, help="maximum USD spend for the search")
    opt.add_argument("--sample-size", type=int, default=6, help="pilot scenarios before full confirmation (0 = full)")
    opt.add_argument("--concurrency", type=int, default=4, help="concurrent eval scenarios per trial")
    opt.add_argument("--judge", default=None, help="judge model id from models.yaml (default: JUDGE_MODEL_ID; required)")
    opt.add_argument("--exclude", default=None, help="comma-separated model ids to exclude from candidates")
    opt.add_argument("--selected-out", default=None, help="output path for selected YAML (default: SELECTED_CONFIG)")
    opt.add_argument("--report-out", default="reports/optimize.csv", help="output path for CSV report")
    opt.set_defaults(func=cmd_optimize)
    args = parser.parse_args()
    args.func(args)


def main_optimize() -> None:
    sys.argv = [sys.argv[0], "optimize", *sys.argv[1:]]
    main()


if __name__ == "__main__":
    main()
