"""Frozen Test sample. Only --live can issue paid requests. No retries or overwrite."""

import argparse
import asyncio
import os
import random
import secrets
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import dotenv_values

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.config import Settings
from adaptive_rag.infra.vector import corpus_info
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.embeddings import MODEL as EMBEDDING
from adaptive_rag.providers.openai import MODEL, OpenAIResponses
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.services.context import Budget, Budgeted, estimate

from . import NEW, ROOT, E, read, render, rows, save, sha, unique
from .capture import clock, elapsed
from .live import LOCK, Meter
from .review_live import visible

DEST = E / "results/final64"
PROTOCOL = DEST / "protocol.json"
RAW = DEST / "samples.jsonl"
TEST = "datasets/test/cases.jsonl"
SEED = 6401
REQUESTS, TOKENS = 120, 180000
STRATA = {
    "single": 2,
    "multi_clause": 3,
    "cross_document": 2,
    "scope": 2,
    "partial": 1,
    "abstain": 1,
    "clarify": 1,
}


def stratify(data):
    rng = random.Random(SEED)

    def group(c):
        return (
            c["primary_type"]
            if c["expected_behavior"] == "answer"
            else c["expected_behavior"]
        )

    return {
        k: rng.sample(sorted(i for i, c in data.items() if group(c) == k), n)
        for k, n in STRATA.items()
    }


def configuration():
    lock = E / "manifests/lock.json"
    if sha(lock) != LOCK or sha(E / TEST) != read(lock)["hashes"][TEST]:
        raise ValueError("snapshot drift")
    root = ROOT / "src/adaptive_rag"
    cfg = Settings.adaptive()
    fields = (
        "top_k",
        "recall_k",
        "text_mode",
        "max_context_chars",
        "rrf_k",
        "bm25_b",
        "bm25_k1",
        "rewrite",
        "reranker_max_length",
        "reranker_batch_size",
        "max_retrieval_hops",
        "max_correction_attempts",
    )
    return dict(
        run="final64",
        version=read(lock)["version"],
        lock=LOCK,
        split="test",
        seed=SEED,
        fingerprint=read(lock)["fingerprint"],
        embedding=EMBEDDING,
        reranker=cfg.reranker_model,
        model=MODEL,
        effort="low",
        max_output_tokens=1600,
        cache=False,
        limits=[REQUESTS, TOKENS],
        shared={k: getattr(cfg, k) for k in fields},
        arms=dict(
            A="dense/chunk",
            B="hybrid/rrf/rerank/chunk",
            C="adaptive/hybrid/rrf/rerank/single:chunk/multi:parent",
        ),
        code={
            p.relative_to(root).as_posix(): sha(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
            and p.suffix in (".py", ".json")
            and "evaluation" not in p.relative_to(root).parts
        },
        runner=sha(Path(__file__)),
        meter=sha(Path(__file__).with_name("live.py")),
    )


def freeze():
    cfg = configuration()
    if MODEL != "gpt-6.2-sol" or PROTOCOL.exists():
        raise ValueError("model or prior protocol")
    cfg["sample"] = stratify(unique(rows(E / TEST), "id"))
    save(PROTOCOL, cfg)


def schedule():
    frozen = read(PROTOCOL)
    cfg = configuration()
    data = unique(rows(E / TEST), "id")
    if frozen != dict(**cfg, sample=stratify(data)):
        raise ValueError("experiment drift")
    ids = sum(frozen["sample"].values(), [])
    return [
        (k, arm, data[k]["query"])
        for i, k in enumerate(ids)
        for arm in ("ABC", "BCA", "CAB")[i % 3]
    ]


class FinalMeter(Meter):
    async def generate(self, system, user):
        reserve = estimate(system, user) + Budget().margin + Budget().reserve
        if self.count >= REQUESTS or self.tokens + reserve > TOKENS:
            self.blocked = "budget"
            raise RuntimeError(self.blocked)
        result = await super().generate(system, user)
        parts = self.client.last_usage
        if (
            not all(
                type(parts.get(k)) is int and parts[k] >= 0
                for k in ("input_tokens", "output_tokens")
            )
            or parts["input_tokens"] + parts["output_tokens"]
            != self.calls[-1]["tokens"]
        ):
            self.blocked = "usage_split"
            raise RuntimeError(self.blocked)
        self.calls[-1].update(parts)
        self.write(usage=parts)
        return result


async def run(args, tmp):
    tasks = schedule()
    if RAW.exists() or (DEST / "usage.json").exists():
        raise ValueError("prior run")
    corpus = load_corpus(NEW)
    if corpus_info(corpus)["fingerprint"] != read(PROTOCOL)["fingerprint"]:
        raise ValueError("corpus drift")
    if Path(args.reranker).name != "bge-reranker-base":
        raise ValueError("reranker")
    s = Settings.adaptive(reranker_model=args.reranker)
    encoder = BGE(offline=True)
    ranker = CrossEncoderScorer(replace(s, offline=True))
    ranker.load()
    key = (
        dotenv_values(args.env_file, interpolate=False) if args.env_file else os.environ
    ).get("OPENAI_API_KEY")
    meter = FinalMeter(OpenAIResponses(key or ""), Path(".cache/final64-ledger.jsonl"))
    model = Budgeted(meter, Budget())
    pipes = {
        "A": RAGPipeline(
            corpus, encoder, model, replace(s, retriever="dense", rerank=False)
        ),
        "B": RAGPipeline(corpus, encoder, model, s, scorer=ranker),
    }
    for pipe in pipes.values():
        await pipe.retrieve("普通订单怎么查看电子发票？", allow_rewrite=False)
    start = clock()
    completed = 0
    try:
        with RAW.open("x", encoding="utf8", newline="\n") as f:
            for k, arm, q in tasks:
                meter.calls.clear()
                meter.label = k + "-" + arm
                pipe = pipes.get(arm)
                if arm == "C":
                    pipe = AdaptiveRAG(
                        corpus,
                        model=model,
                        settings=replace(
                            s, business_db_path=tmp / (k + ".db"), session_id=k
                        ),
                        retriever=pipes["B"].index,
                        scorer=ranker,
                    )
                    pipe.retrieval()
                try:
                    t = perf_counter()
                    r = await pipe.ask(q)
                    ms = elapsed(t)
                    if meter.blocked:
                        raise RuntimeError(meter.blocked)
                    record = dict(
                        id=k,
                        arm=arm,
                        protocol=sha(PROTOCOL),
                        query=q,
                        answer=r.answer.model_dump(),
                        context=r.context.text,
                        skipped=r.context.skipped_ids,
                        trace=r.trace,
                        calls=meter.calls,
                        ms=ms,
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
                    if arm == "C":
                        await pipe.close()
    finally:
        save(
            DEST / "usage.json",
            dict(
                start=start,
                end=clock(),
                completed=completed,
                attempts=meter.count,
                known_tokens=meter.tokens,
                blocked=meter.blocked,
            ),
        )


def blind():
    records = rows(RAW)
    if [(r["id"], r["arm"], r["query"]) for r in records] != schedule():
        raise ValueError("incomplete sample")
    queue = []
    mapping = {}
    secrets.SystemRandom().shuffle(records)
    for i, r in enumerate(records):
        code = f"R{i + 1:02d}"
        mapping[code] = [r["id"], r["arm"]]
        queue.append(
            dict(
                code=code,
                id=r["id"],
                query=r["query"],
                answer=r["answer"],
                visible=visible(r),
            )
        )
    path = Path(".cache/final64-blind")
    path.mkdir(exist_ok=False)
    save(path / "queue.json", queue)
    save(path / "mapping.json", mapping)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument(
        "--live", action="store_true", help="paid, requires separate approval"
    )
    g.add_argument("--blind", action="store_true")
    p.add_argument("--env-file", type=Path)
    p.add_argument("--reranker", default=Settings().reranker_model)
    args = p.parse_args()
    if args.freeze:
        freeze()
    elif args.live:
        with TemporaryDirectory() as d:
            asyncio.run(run(args, Path(d)))
    elif args.blind:
        blind()
    else:
        print(len(schedule()), "planned, no API calls")
