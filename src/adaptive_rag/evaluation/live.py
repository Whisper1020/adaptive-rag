"""Pre-registered Dev pairs. Offline by default, one exclusive live run per checkout."""

import argparse
import asyncio
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.config import Settings
from adaptive_rag.generation.prompts import SYSTEM
from adaptive_rag.infra.vector import fingerprint
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.openai import MODEL, OpenAIResponses, request_tokens
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.services.context import Budget, Budgeted, estimate

from . import NEW, E, digest, read, render, rows, save, sha, unique
from .capture import clock, elapsed

IDS = (
    "d004",
    "d027",
    "d002",
    "d029",
    "d006",
    "d058",
    "d001",
    "d019",
    "d018",
    "d033",
    "d098",
    "d100",
)
LOCK = "2f9a59fd738d140266044a7dd4ad6e4796d11d6aa9ea9826a00e12c993c82c7f"
LIMIT, CAP = 120, 240000
OUT = E / "results/live61"
LEDGER = Path(".cache/phase61-live-ledger.jsonl")


def questions():
    lock = E / "manifests/lock.json"
    path = "datasets/development/cases.jsonl"
    if sha(lock) != LOCK or sha(E / path) != read(lock)["hashes"][path]:
        raise ValueError("Dev lock drift")
    data = unique(rows(E / path), "id")
    return [(k, data[k]["query"]) for k in IDS]


class Meter:
    """Serial, fail closed even if a graph node swallows a provider error."""

    model_name = MODEL

    def __init__(self, client, path):
        self.client = client
        self.path = path
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch(exist_ok=False)
        self.count = self.tokens = 0
        self.blocked = None
        self.calls = []
        self.label = ""

    def write(self, **data):
        with self.path.open("a", encoding="utf8") as f:
            f.write(
                render(dict(n=self.count, label=self.label, at=clock(), **data)) + "\n"
            )
            f.flush()
            os.fsync(f.fileno())

    async def generate(self, system, user):
        if self.blocked:
            raise RuntimeError(self.blocked)
        reserve = estimate(system, user) + Budget().margin + Budget().reserve
        if self.count >= LIMIT or self.tokens + reserve > CAP:
            self.blocked = "budget"
            raise RuntimeError(self.blocked)
        self.blocked = "unaccounted"
        self.count += 1
        self.write(reserve=reserve, system_hash=digest(system.encode()), user=user)
        request_tokens.set(None)
        start = perf_counter()
        raw = await self.client.generate(system, user)
        used = request_tokens.get()
        if type(used) is not int or not 0 < used <= reserve:
            raise RuntimeError(self.blocked)
        self.tokens += used
        call = dict(
            n=self.count,
            tokens=used,
            ms=elapsed(start),
            generation=system == SYSTEM,
            raw=raw,
        )
        self.write(response=call)
        self.calls.append(call)
        self.blocked = None
        return raw


def client(args):
    if not args.live:
        return None
    if MODEL != "gpt-6.2-sol" or OUT.exists():
        raise ValueError("unexpected model or prior results")
    from dotenv import dotenv_values

    key = (
        dotenv_values(args.env_file, interpolate=False) if args.env_file else os.environ
    ).get("OPENAI_API_KEY")
    return Meter(OpenAIResponses(key or ""), LEDGER)


async def run(args, tmp):
    pairs = questions()
    corpus = load_corpus(NEW)
    if fingerprint(corpus) != read(E / "manifests/lock.json")["fingerprint"]:
        raise ValueError("corpus drift")
    frozen = unique(rows(E / "results/rc1/v2-development-D.jsonl"), "id")
    cfg = Settings.adaptive(
        offline=not args.live,
        reranker_model=args.reranker,
        business_db_path=tmp / "demo.sqlite3",
    )
    scorer = CrossEncoderScorer(replace(cfg, offline=True))
    scorer.load()
    encoder = BGE(offline=True)
    meter = client(args)
    model = Budgeted(meter, Budget()) if meter else None
    fixed = RAGPipeline(corpus, encoder, model=model, settings=cfg, scorer=scorer)
    graph = AdaptiveRAG(
        corpus, model=model, settings=cfg, retriever=fixed.index, scorer=scorer
    )
    try:
        graph.retrieval()
        await fixed.retrieve("普通订单怎么查看电子发票？", allow_rewrite=False)
        if meter:
            OUT.mkdir(exist_ok=False)
            meta = dict(
                start=clock(),
                lock=LOCK,
                model=MODEL,
                ids=IDS,
                runner=sha(Path(__file__)),
                limits=[LIMIT, CAP],
                reranker=Path(args.reranker).name,
            )
            save(OUT / "meta.json", meta)
        for i, (k, q) in enumerate(pairs):
            arms = [("D", fixed), ("Adaptive", graph)]
            for arm, pipe in reversed(arms) if i % 2 else arms:
                if meter:
                    meter.label = f"{k}-{arm}"
                    meter.calls.clear()
                start = perf_counter()
                result = await pipe.ask(q)
                ms = elapsed(start)
                if meter and meter.blocked:
                    raise RuntimeError(meter.blocked)
                ctx = result.context
                t = result.trace
                if arm == "D" and (
                    t["failures"]
                    or digest(ctx.text.encode())
                    != frozen[k]["contexts"]["chunk"]["text_sha256"]
                ):
                    raise ValueError(f"fixed context drift {k}")
                if meter and result.answer is None:
                    raise ValueError("no answer")
                record = dict(
                    id=k,
                    arm=arm,
                    query=q,
                    ms=ms,
                    context=ctx.text,
                    skipped=ctx.skipped_ids,
                    answer=result.answer.model_dump() if result.answer else None,
                    trace=t,
                    calls=meter.calls if meter else [],
                )
                # Only a model name, never the host's directory.
                data = render(record).replace(
                    render(args.reranker), render(Path(args.reranker).name)
                )
                if meter:
                    with (OUT / "pairs.jsonl").open("a", encoding="utf8") as f:
                        f.write(data + "\n")
                        f.flush()
                        os.fsync(f.fileno())
            print(k, (meter.count, meter.tokens) if meter else "offline", flush=True)
        if meter:
            save(
                OUT / "meta.json",
                dict(**meta, end=clock(), requests=meter.count, tokens=meter.tokens),
            )
    finally:
        await graph.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--live",
        action="store_true",
        help="Paid OpenAI calls, capped at 120 requests and 240000 tokens",
    )
    p.add_argument("--env-file", type=Path)
    p.add_argument("--reranker", default=Settings().reranker_model)
    with TemporaryDirectory() as d:
        asyncio.run(run(p.parse_args(), Path(d)))
