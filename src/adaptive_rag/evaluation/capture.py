"""Capture immutable rankings first. Only the question is passed to RAGPipeline."""

import argparse
import asyncio
import platform
import subprocess
from dataclasses import replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from adaptive_rag.config import Settings
from adaptive_rag.infra.vector import fingerprint
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.embeddings import BGE, MODEL
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.retrieval.context import build_context

from . import NEW, OLD, SPLITS, E, digest, read, render, rows, save, sha


def clock():
    return datetime.now().astimezone().isoformat()


def elapsed(t):
    return (perf_counter() - t) * 1000


def context_record(ctx, ms):
    return dict(
        ids=[c.chunk_id for c in ctx.evidence],
        skipped=list(ctx.skipped_ids),
        chars=len(ctx.text),
        text_sha256=digest(ctx.text.encode()),
        ms=ms,
    )


async def sample(pipe, q, group):
    start = perf_counter()
    try:
        result = await pipe.ask(q)
        t = result.trace
        if t.get("reranker"):
            t["reranker"]["model"] = Path(t["reranker"]["model"]).name
        contexts = {"chunk": context_record(result.context, t["ms"]["context"])}
        if group == "D":
            if result.hits and not t["reranked"]:
                t["failures"].append("missing_rerank")
            parent = replace(pipe.settings, context="parent")
            s = perf_counter()
            ctx = build_context(pipe.corpus, result.hits, parent)
            contexts["parent"] = context_record(ctx, elapsed(s))
        status = "degraded" if t["failures"] else "ok" if result.hits else "empty"
        return dict(status=status, trace=t, contexts=contexts)
    except Exception as exc:
        return dict(status="error", error=type(exc).__name__, ms=elapsed(start))


async def run(out, ranker):
    lock = read(E / "manifests/lock.json")
    for k, h in lock["hashes"].items():
        if sha(E / k) != h:
            raise ValueError(f"dataset drift {k}")
    frozen = read(E / "manifests/phase5.json")
    out.mkdir(parents=True, exist_ok=False)
    import torch

    meta = dict(
        run_id=out.name,
        start=clock(),
        code=subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        platform=platform.platform(),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        dependencies={k: version(k) for k in frozen["dependencies"]},
        dataset_version=lock["version"],
        lock=sha(E / "manifests/lock.json"),
        baseline=sha(E / "manifests/phase5.json"),
        capture=sha(Path(__file__)),
        embedding=MODEL,
        ranker=Path(ranker).name,
        cache="off",
        requests=0,
        corpora={},
    )
    s = Settings(offline=True, reranker_model=ranker)
    for key in (
        "recall_k",
        "top_k",
        "rrf_k",
        "max_context_chars",
        "text_mode",
        "bm25_k1",
        "bm25_b",
        "reranker_batch_size",
        "reranker_max_length",
        "context",
        "rewrite",
    ):
        if getattr(s, key) != frozen["adaptive_settings"][key]:
            raise ValueError(key)
    t = perf_counter()
    encoder = BGE(offline=True)
    meta["embedding_load_ms"] = elapsed(t)
    scorer = CrossEncoderScorer(replace(s, rerank=True))
    t = perf_counter()
    scorer.load()
    meta["reranker_load_ms"] = elapsed(t)
    for label, folder in [("v1", OLD), ("v2", NEW)]:
        t = perf_counter()
        corpus = load_corpus(folder)
        summary = dict(
            parse_ms=elapsed(t),
            fingerprint=fingerprint(corpus),
            documents=len(corpus.documents),
            chunks=len(corpus.chunks),
            groups={},
        )
        if summary["fingerprint"] != (
            lock["fingerprint"] if label == "v2" else frozen["v1"]
        ):
            raise ValueError("corpus drift")
        meta["corpora"][label] = summary
        tests = {"probes": E / "datasets/regression/probes.jsonl"}
        if label == "v2":
            tests.update({k: E / "datasets" / k / "cases.jsonl" for k in SPLITS})
        for g, mode in zip("ABCD", ("dense", "bm25", "hybrid", "hybrid"), strict=True):
            if label == "v1" and g != "D":
                continue
            cfg = replace(s, retriever=mode, rerank=g == "D")
            t = perf_counter()
            pipeline = RAGPipeline(corpus, encoder, settings=cfg, scorer=scorer)
            item = dict(
                index_ms=elapsed(t), retriever=mode, rerank=cfg.rerank, datasets={}
            )
            if g != "B":
                item["dimension"] = int(
                    getattr(pipeline.index, "dense", pipeline.index).matrix.shape[1]
                )
                if item["dimension"] != 512:
                    raise ValueError("unexpected dimension")
            summary["groups"][g] = item
            warm = await sample(pipeline, "普通订单怎么查看电子发票？", g)
            if warm["status"] != "ok":
                raise ValueError("warmup failed")
            item["first_excluded_ms"] = warm["trace"]["ms"]
            for split, path in tests.items():
                if split == "probes" and g != "D":
                    continue
                dest = out / f"{label}-{split}-{g}.jsonl"
                records = rows(path)
                with dest.open("x", encoding="utf8", newline="\n") as fp:
                    for q in records:
                        data = await sample(pipeline, q["query"], g)
                        fp.write(
                            render(dict(id=q["id"], run_id=out.name, **data)) + "\n"
                        )
                item["datasets"][split] = dict(
                    n=len(records),
                    dataset_hash=sha(path),
                    file=dest.name,
                    hash=sha(dest),
                )
                print(label, split, g, len(records), flush=True)
                save(out / "run.json", meta)
    meta["end"] = clock()
    save(out / "run.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reranker", default=Settings().reranker_model)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    if not args.run.isidentifier():
        p.error("choose a fresh identifier")
    asyncio.run(run(E / "results" / args.run, args.reranker))
