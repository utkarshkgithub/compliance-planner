"""Command line: `python -m compliance_planner.cli ingest` and `... ask "<scenario>"`."""

import argparse
import asyncio
from collections import Counter
import json
import logging
import os
import pathlib
import time

from compliance_planner.config import load_settings
from compliance_planner.index import build_index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient, load_models_config
from compliance_planner.pipeline import dump_result
from compliance_planner.precedence import load_manifest
from compliance_planner.service import build_planner, effective_cap, retry_policy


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
            return await planner.run(args.scenario, effective_cap(s, args.max_cost_usd))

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
    manifest = load_manifest(s.manifest_path, as_of_date=s.as_of_date)
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")) if args.ids else None)
    if args.resume:
        out = pathlib.Path(args.resume)
    else:
        out = ev.run_dir(pathlib.Path("reports/eval"), args.label + ("-retrieval" if args.retrieval_only else ""))
    partial = out / "end_to_end_rows.partial.jsonl"  # one line per finished scenario, so a stopped run can resume
    done_rows = [json.loads(l) for l in partial.read_text().splitlines() if l.strip()] if partial.exists() else []
    done_rows = [r for r in done_rows if r["error"] is None]  # failed scenarios are tried again

    async def go() -> dict:
        async with LLMClient() as llm:
            planner = build_planner(s, llm, use_cache=False)  # every scenario must really run
            queries = await ev.queries_for(planner, scenarios, pathlib.Path("data/eval/queries.json"))
            report = {"label": args.label, "retrieval": ev.evaluate_retrieval(planner, scenarios, queries)}
            report["models_by_step"] = planner.chains
            if not args.retrieval_only:
                models = {m.id: m for m in load_models_config(s.models_config_path)}
                judge_id = os.getenv("JUDGE_MODEL_ID") or s.model_id or next(iter(models))

                done = len(done_rows)

                def progress(row: dict) -> None:
                    nonlocal done
                    done += 1
                    with partial.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"  [{done}/{len(scenarios)}] {row['id']} coverage={row['key_point_coverage']:.2f} "
                          f"latency={row['latency_ms'] / 1000:.0f}s"
                          + (f" FAILED {row['error']}" if row.get('error') else ""), flush=True)

                report["end_to_end"] = await ev.evaluate_end_to_end(
                    planner, llm, models[judge_id], manifest, scenarios, s.default_max_cost_usd, on_row=progress,
                    done_rows=done_rows,
                )
                report["judge_model"] = judge_id
            return report

    report = asyncio.run(go())
    for stage in ("retrieval", "end_to_end"):
        if stage in report:
            with (out / f"{stage}_rows.jsonl").open("w", encoding="utf-8") as f:
                for row in report[stage]["rows"]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {k: (v["summary"] if isinstance(v, dict) and "summary" in v else v) for k, v in report.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"report: {out}")


def cmd_cache_bench(args: argparse.Namespace) -> None:
    from compliance_planner import evaluation as ev

    s = load_settings()
    scenarios = ev.load_scenarios(pathlib.Path(args.scenarios), set(args.ids.split(",")))
    (burst,) = ev.load_scenarios(pathlib.Path(args.scenarios), {args.burst_id})
    out = ev.run_dir(pathlib.Path("reports/eval"), args.label + "-cache")

    async def go() -> dict:
        async with LLMClient() as llm:
            planner = build_planner(s, llm, use_cache=True)
            return await ev.evaluate_cache(planner, scenarios, burst, args.concurrency, s.default_max_cost_usd)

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

    async def go() -> dict:
        async with LLMClient() as llm:
            policy = retry_policy(s)
            if args.rate_limit_max_wait_s is not None:
                policy = dataclasses.replace(policy, rate_limit_max_wait_s=args.rate_limit_max_wait_s)
            gateway = Gateway(models, {step: chain for step in ("decompose", "plan", "verify")}, llm, CostMeter(s.total_budget_usd), policy)
            settings = dataclasses.replace(s, request_timeout_s=args.request_timeout_s) if args.request_timeout_s else s
            planner = build_planner(settings, llm, use_cache=False, gateway=gateway)
            return await ev.evaluate_load(planner, gateway, scenarios, args.concurrency, effective_cap(s, None))

    report = asyncio.run(go())
    report["summary"]["primary_timeout_s"] = args.primary_timeout_s
    report["summary"]["rate_limit_max_wait_s"] = args.rate_limit_max_wait_s or s.rate_limit_max_wait_s
    report["summary"]["request_timeout_s"] = args.request_timeout_s or s.request_timeout_s
    with (out / "load_rows.jsonl").open("w", encoding="utf-8") as f:
        for row in report["rows"]:
            f.write(json.dumps(row) + "\n")
    (out / "summary.json").write_text(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {out}")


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
    ev.set_defaults(func=cmd_eval)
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
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
