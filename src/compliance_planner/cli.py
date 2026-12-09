"""Command line: `python -m compliance_planner.cli ingest` and `... ask "<scenario>"`."""

import argparse
import asyncio
from collections import Counter
import json
import logging
import time

from compliance_planner.config import load_settings
from compliance_planner.index import build_index
from compliance_planner.ingestion import ClauseEmbedder
from compliance_planner.llm import LLMClient
from compliance_planner.pipeline import dump_result
from compliance_planner.precedence import load_manifest
from compliance_planner.service import build_planner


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
            return await planner.run(args.scenario, args.max_cost_usd or s.default_max_cost_usd)

    result = asyncio.run(go())
    if args.show_sources:
        for i, c in enumerate(result.sources, start=1):
            print(f"[S{i}] {c.doc} p{c.page} {c.section}")
        print()
    print(dump_result(result))
    if result.dropped:
        print(f"\n# {len(result.dropped)} claim(s)/citation(s) removed by verification:")
        print(json.dumps(result.dropped, indent=2, ensure_ascii=False))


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
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
