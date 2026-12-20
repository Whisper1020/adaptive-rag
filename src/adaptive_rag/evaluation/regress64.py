"""Optional three-question Dev follow-up. Carries forward the Test spend."""

import argparse
import asyncio
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import dotenv_values

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.config import Settings
from adaptive_rag.infra.vector import fingerprint
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.openai import OpenAIResponses
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.services.context import Budget, Budgeted

from . import NEW, read, render, rows, save, sha
from .capture import clock, elapsed
from .final64 import DEST, PROTOCOL, RAW, REQUESTS, TOKENS, FinalMeter, schedule
from .live import questions

DEV = ("d018", "d098", "d100")


def previous_spend(samples, usage, tasks):
    if (
        usage["blocked"]
        or usage["completed"] != len(tasks)
        or [(r["id"], r["arm"], r["query"]) for r in samples] != tasks
    ):
        raise ValueError("Test incomplete")
    calls = [c for r in samples for c in r["calls"]]
    attempts, total = usage["attempts"], usage["known_tokens"]
    if (
        [c["n"] for c in calls] != list(range(1, attempts + 1))
        or sum(c["tokens"] for c in calls) != total
        or attempts >= REQUESTS
        or total >= TOKENS
    ):
        raise ValueError("invalid or spent budget")
    return attempts, total


async def run(args, tmp):
    samples = rows(RAW)
    count, total = previous_spend(samples, read(DEST / "usage.json"), schedule())
    if any(r["protocol"] != sha(PROTOCOL) for r in samples):
        raise ValueError("changed protocol")
    data = dict(questions())
    path = DEST / "dev-live.jsonl"
    if path.exists() or (DEST / "dev-usage.json").exists():
        raise ValueError("prior Dev run")
    corpus = load_corpus(NEW)
    if (
        fingerprint(corpus) != read(PROTOCOL)["fingerprint"]
        or Path(args.reranker).name != "bge-reranker-base"
    ):
        raise ValueError("settings drift")
    cfg = Settings.adaptive(reranker_model=args.reranker)
    scorer = CrossEncoderScorer(replace(cfg, offline=True))
    scorer.load()
    encoder = BGE(offline=True)
    key = (
        dotenv_values(args.env_file, interpolate=False) if args.env_file else os.environ
    ).get("OPENAI_API_KEY")
    meter = FinalMeter(OpenAIResponses(key or ""), Path(".cache/dev64-ledger.jsonl"))
    meter.count, meter.tokens = count, total
    start = clock()
    completed = 0
    try:
        with path.open("x", encoding="utf8", newline="\n") as f:
            for k in DEV:
                meter.calls.clear()
                meter.label = k + "-C"
                graph = AdaptiveRAG(
                    corpus,
                    encoder,
                    Budgeted(meter, Budget()),
                    replace(cfg, business_db_path=tmp / (k + ".db")),
                    scorer=scorer,
                )
                try:
                    graph.retrieval()
                    t = perf_counter()
                    r = await graph.ask(data[k])
                    if meter.blocked:
                        raise RuntimeError(meter.blocked)
                    record = dict(
                        id=k,
                        arm="C",
                        protocol=sha(PROTOCOL),
                        query=data[k],
                        ms=elapsed(t),
                        answer=r.answer.model_dump(),
                        context=r.context.text,
                        skipped=r.context.skipped_ids,
                        trace=r.trace,
                        calls=meter.calls,
                    )
                    f.write(
                        render(record).replace(
                            render(args.reranker), render("bge-reranker-base")
                        )
                        + "\n"
                    )
                    f.flush()
                    os.fsync(f.fileno())
                    completed += 1
                    print(completed, meter.count, meter.tokens, flush=True)
                finally:
                    await graph.close()
    finally:
        save(
            DEST / "dev-usage.json",
            dict(
                start=start,
                end=clock(),
                completed=completed,
                attempts=meter.count - count,
                known_tokens=meter.tokens - total,
                combined_attempts=meter.count,
                combined_tokens=meter.tokens,
                blocked=meter.blocked,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--reranker", default=Settings().reranker_model)
    args = parser.parse_args()
    if args.live:
        with TemporaryDirectory() as d:
            asyncio.run(run(args, Path(d)))
    else:
        print("No requests. Optional C regression:", DEV)
