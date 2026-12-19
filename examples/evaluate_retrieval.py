"""Offline A-D benchmark. --live-rewrite runs only E and spends real API usage."""

import argparse
import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter

from adaptive_rag.config import Settings
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.embeddings import MODEL as EMBEDDING
from adaptive_rag.providers.openai import MODEL as LLM
from adaptive_rag.providers.openai import OpenAIResponses
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus

ROOT = Path(__file__).resolve().parents[1]
PROBE = "如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？"
GROUPS = {"A": "dense", "B": "bm25", "C": "hybrid", "D": "hybrid", "E": "hybrid"}


def metrics(expected, docs, candidates):
    first = next((i for i, d in enumerate(docs[:5], 1) if d in expected), None)
    return dict(
        top1=int(first == 1),
        any5=int(first is not None),
        all5=int(expected.issubset(docs[:5])),
        rr5=1 / first if first else 0.0,
        candidate_any=int(bool(expected.intersection(candidates))),
        candidate_all=int(expected.issubset(candidates)),
        candidates=len(candidates),
        final=len(docs),
    )


def summarize(rows):
    counts = ("top1", "any5", "all5", "candidate_any", "candidate_all")
    return dict(
        n=len(rows),
        counts={key: sum(row["metrics"][key] for row in rows) for key in counts},
        means={
            key: round(mean(row["metrics"][key] for row in rows), 6)
            for key in rows[0]["metrics"]
        },
        mean_ms={
            key: round(mean(row["ms"][key] for row in rows), 4) for key in rows[0]["ms"]
        },
        degraded=[row["id"] for row in rows if row["failures"]],
    )


async def run(args):
    questions = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not questions or any(not q["relevant_doc_ids"] for q in questions):
        raise ValueError("评测集或相关文档标注为空")
    corpus = load_corpus(ROOT / "knowledge")

    def source(key):
        return Path(corpus.chunks[key].source).stem

    groups = ["E"] if args.live_rewrite else list(args.groups)
    model = (
        OpenAIResponses(os.getenv("OPENAI_API_KEY", "")) if args.live_rewrite else None
    )
    meta = dict(
        documents=len(corpus.documents),
        chunks=len(corpus.chunks),
        mode=args.text_mode,
        recall_k=args.recall_k,
        top_k=5,
        rrf_k=60,
        llm=LLM if model else None,
    )
    encoder = None
    if any(g != "B" for g in groups):
        start = perf_counter()
        encoder = BGE(offline=True)
        meta.update(
            embedding=EMBEDDING,
            embedding_device="cpu",
            embedding_load_ms=round((perf_counter() - start) * 1000, 2),
        )
    summary = {"settings": meta, "groups": {}, "cases": {}}
    results = {}
    for group in groups:
        s = Settings(
            retriever=GROUPS[group],
            text_mode=args.text_mode,
            recall_k=args.recall_k,
            rewrite=group == "E",
            rerank=group in ("D", "E"),
            reranker_model=args.reranker_model,
            reranker_device=args.device,
            reranker_batch_size=args.batch_size,
            offline=not args.live_rewrite,
        )
        scorer = None
        if s.rerank:
            # The optional online service only rewrites. Model weights stay local.
            scorer = CrossEncoderScorer(replace(s, offline=True))
            scorer.load()
            meta.update(
                reranker=Path(s.reranker_model).name
                if Path(s.reranker_model).is_dir()
                else s.reranker_model,
                reranker_device=s.reranker_device,
                batch_size=s.reranker_batch_size,
                reranker_max_length=s.reranker_max_length,
                reranker_load_ms=round(scorer.load_ms, 2),
            )
        start = perf_counter()
        pipeline = RAGPipeline(
            corpus, encoder, settings=s, scorer=scorer, rewrite_model=model
        )
        build_ms = round((perf_counter() - start) * 1000, 2)
        rows = []
        cases = {}
        # Extra local probe excluded from the 65 questions and never sent to an LLM.
        for q in questions + ([] if model else [dict(id="xinjiang", query=PROBE)]):
            result = await pipeline.ask(q["query"])
            tr = result.trace
            if any(not reason.startswith("rewrite:") for reason in tr["failures"]):
                raise RuntimeError(
                    f"{group}/{q['id']} 降级，不能计为完整评测 {tr['failures']}"
                )
            if s.rerank and (
                not tr["reranked"] or any(h.source != "rerank" for h in result.hits)
            ):
                raise RuntimeError("未完成真实精排")
            if q["id"] in {"r009", "r023", "r034", "xinjiang"}:

                def compact(hits):
                    return [[h["id"], round(h["score"], 7)] for h in hits]

                cases[q["id"]] = dict(
                    query=q["query"],
                    final=compact(tr["final"]),
                    before=compact(tr["merged"]),
                    after=compact(tr["reranked"] or []),
                )
            if "relevant_doc_ids" not in q:
                continue
            docs = [source(h.chunk.chunk_id) for h in result.hits]
            candidates = [source(h["id"]) for h in tr["merged"]]
            metric = metrics(set(q["relevant_doc_ids"]), docs, candidates)
            row = dict(id=q["id"], metrics=metric, ms=tr["ms"], failures=tr["failures"])
            if args.details:
                row["trace"] = tr
            rows.append(row)
        report = summarize(rows)
        report["index_build_ms"] = build_ms
        if model:
            report["total_tokens"] = model.total_tokens
        summary["groups"][group] = report
        summary["cases"][group] = cases
        results[group] = rows
        print(group, json.dumps(report, ensure_ascii=False), flush=True)
    if "A" in results:
        for group, rows in results.items():
            if group == "A":
                continue
            for direction, sign in (("rr5_up", 1), ("rr5_down", -1)):
                summary["groups"][group][direction] = [
                    r["id"]
                    for r, a in zip(rows, results["A"], strict=True)
                    if sign * (r["metrics"]["rr5"] - a["metrics"]["rr5"]) > 0
                ]
    if args.details:
        args.details.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    print(json.dumps(meta, ensure_ascii=False))
    if args.output:
        args.output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--groups", nargs="+", choices=list("ABCD"), default=list("ABCD")
    )
    choice.add_argument(
        "--live-rewrite", action="store_true", help="仅执行 E 组，每题一次付费改写请求"
    )
    parser.add_argument("--reranker-model", default=Settings().reranker_model)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--text-mode", choices=["body", "section", "full"], default="section"
    )
    parser.add_argument("--recall-k", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--details", type=Path)
    asyncio.run(run(parser.parse_args()))
