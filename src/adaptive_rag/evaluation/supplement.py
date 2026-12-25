"""Offline unless 'live' is explicitly requested. A run is exclusive, serial and never retried."""

import argparse
import asyncio
import json
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from dotenv import dotenv_values

from adaptive_rag.agents.intent import INTENT, IntentClassifier
from adaptive_rag.agents.router import ROUTE
from adaptive_rag.generation.correction import CORRECT
from adaptive_rag.generation.prompts import SYSTEM
from adaptive_rag.guardrails.faithfulness import CHECK
from adaptive_rag.providers.openai import MODEL, OpenAIResponses, request_tokens
from adaptive_rag.services.context import Budget, Budgeted, estimate

from . import NEW, read, render, rows, save, sha
from .capture import clock
from .live import Meter
from .supplement_plan import CAPS, DEST, PLAN, freeze, tasks, verify


class BatchMeter(Meter):
    """Inherit the 6.1 meter per turn, checking aggregate limits before every dispatch."""

    def __init__(self, client, path, limits):
        super().__init__(client, path)
        self.limits = limits
        self.previous = self.used = 0
        self.prompts = []

    def start(self, label):
        self.previous += self.count
        self.used += self.tokens
        self.count = self.tokens = 0
        self.calls = []
        self.label = label
        self.prompts = []

    @property
    def attempts(self):
        return self.previous + self.count

    @property
    def total(self):
        return self.used + self.tokens

    def write(self, **data):
        if "response" in data:
            data["response"]["n"] = self.attempts
        super().write(global_n=self.attempts, **data)

    async def generate(self, system, user):
        if self.blocked:
            raise RuntimeError(self.blocked)
        reservation = estimate(system, user) + Budget().margin + Budget().reserve
        if self.attempts >= self.limits[0] or self.total + reservation > self.limits[1]:
            self.blocked = "budget"
            raise RuntimeError("budget")
        if system in (SYSTEM, CORRECT):
            self.prompts.append(user)
        raw = await super().generate(system, user)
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
        return raw


def elapsed(t):
    return round((time.perf_counter() - t) * 1000, 6)


async def classify(q, model):
    classifier = IntentClassifier()
    t = time.perf_counter()
    result, trace = await classifier.classify(
        q, model, "rules" if model is None else "hybrid"
    )
    return dict(ms=elapsed(t), prediction=result.label.value, trace=trace)


async def prepare(model, reranker):
    from adaptive_rag.config import Settings
    from adaptive_rag.infra.vector import corpus_info
    from adaptive_rag.pipeline import RAGPipeline
    from adaptive_rag.providers.embeddings import BGE
    from adaptive_rag.providers.reranker import CrossEncoderScorer
    from adaptive_rag.retrieval import load_corpus

    corpus = load_corpus(NEW)
    if corpus_info(corpus)["fingerprint"] != read(PLAN)["fingerprint"]:
        raise ValueError("corpus drift")
    if Path(reranker).name != "bge-reranker-base":
        raise ValueError("unexpected ranker")
    settings = Settings.adaptive(reranker_model=reranker)
    ranker = CrossEncoderScorer(replace(settings, offline=True))
    ranker.load()
    pipe = RAGPipeline(corpus, BGE(offline=True), model, settings, scorer=ranker)
    _, trace = await pipe.retrieve("普通订单怎么查看电子发票？", allow_rewrite=False)
    if trace["failures"] or not trace.get("reranked"):
        raise RuntimeError("warmup degraded")
    return corpus, settings, pipe, ranker


async def ask(state, model, meter, tmp, k, arm, q):
    from adaptive_rag.agents.graph import AdaptiveRAG

    corpus, s, fixed, ranker = state
    pipe = fixed
    if arm == "B":
        pipe = AdaptiveRAG(
            corpus,
            model=model,
            settings=replace(s, business_db_path=tmp / (k + ".db"), session_id=k),
            retriever=fixed.index,
            scorer=ranker,
        )
        pipe.retrieval()
    try:
        t = time.perf_counter()
        result = await pipe.ask(q)
        ms = elapsed(t)
        context = result.context.text if meter.prompts else ""
        if any(not context or context not in prompt for prompt in meter.prompts):
            raise ValueError("visible context mismatch")
        return dict(
            ms=ms,
            answer=result.answer.model_dump(mode="json"),
            context=context,
            skipped=result.context.skipped_ids,
            trace=result.trace,
        )
    finally:
        if arm == "B":
            await pipe.close()


def status(group):
    folder = DEST / group
    path = folder / "records.jsonl"
    run = folder / "usage.json"
    ledger = Path(".cache") / f"resume-{group}.jsonl"
    log = rows(ledger) if ledger.exists() else []
    stamps = [r for r in log if "reserve" in r]
    done = [r for r in log if "response" in r]
    records = rows(path) if path.exists() else []
    batch = tasks(group)
    if [(x["id"], x["arm"], x["query"]) for x in records] != batch[
        : len(records)
    ] or any(x["protocol"] != sha(PLAN) for x in records):
        raise ValueError("order or protocol drift")
    usage = read(run) if run.exists() else {}
    if usage and usage["raw_sha256"] != sha(path):
        raise ValueError("record drift")
    return dict(
        group=group,
        completed=len(records),
        pending=[x[:2] for x in batch[len(records) :]],
        usage=usage,
        local_ledger=dict(
            attempts=len(stamps),
            known=sum(r["response"]["tokens"] for r in done),
            unknown=len(stamps) - len(done),
        ),
    )


def complete(group):
    result = status(group)
    if result["pending"] or result["usage"].get("state") != "complete":
        raise ValueError("incomplete run")
    records = rows(DEST / group / "records.jsonl")
    calls = [c for x in records for c in x["calls"]]
    if (
        [x["n"] for x in calls] != list(range(1, result["usage"]["requests"] + 1))
        or sum(c["tokens"] for c in calls) != result["usage"]["tokens"]
        or any(c["input_tokens"] + c["output_tokens"] != c["tokens"] for c in calls)
    ):
        raise ValueError("meter mismatch")
    return records


def charge_totals(calls):
    return dict(
        requests=len(calls),
        **{
            k: sum(c[k] for c in calls)
            for k in ["tokens", "input_tokens", "output_tokens"]
        },
    )


async def collect(
    group, client=None, reranker="BAAI/bge-reranker-base", smoke_dir=None
):
    smoke = smoke_dir is not None
    if (client is None) != (group == "rules"):
        raise ValueError("wrong provider")
    if smoke and not isinstance(client, Stub):
        raise ValueError("offline only")
    if not smoke and client and not isinstance(client, OpenAIResponses):
        raise ValueError("live client")
    batch = tasks(group)
    if smoke:
        batch = (
            [
                (
                    "d004",
                    arm,
                    rows(Path("eval/datasets/development/cases.jsonl"))[3]["query"],
                )
                for arm in "AB"
            ]
            if group == "generation"
            else [("smoke1", "I-B", "你好"), ("smoke2", "I-B", "开票的条件是什么")]
        )
    folder = (smoke_dir if smoke else DEST) / group
    ledger = (smoke_dir or Path(".cache")) / f"resume-{group}.jsonl"
    if ledger.exists():
        raise FileExistsError(ledger)
    folder.mkdir(exist_ok=False, parents=True)
    out = folder / "records.jsonl"
    meter = BatchMeter(client, ledger, CAPS[group]) if client else None
    model = Budgeted(meter, Budget()) if meter else None
    stamp = sha(PLAN)
    begin = clock()
    count = 0
    finish = "interrupted"
    with (
        tempfile.TemporaryDirectory(dir=folder if smoke else None) as temp,
        out.open("x", encoding="utf8", newline="\n") as f,
    ):
        try:
            state = await prepare(model, reranker) if group == "generation" else None
            for k, arm, q in batch:
                if meter:
                    meter.start(k + "-" + arm)
                data = (
                    await ask(state, model, meter, Path(temp), k, arm, q)
                    if state
                    else await classify(q, model)
                )
                if meter and meter.blocked:
                    save(
                        folder / "interrupted.json",
                        dict(id=k, arm=arm, partial=data, reason=meter.blocked),
                    )
                    raise RuntimeError(meter.blocked)
                entry = dict(
                    id=k,
                    arm=arm,
                    query=q,
                    protocol=stamp,
                    **data,
                    calls=meter.calls if meter else [],
                )
                f.write(
                    render(entry).replace(render(reranker), render("bge-reranker-base"))
                    + "\n"
                )
                f.flush()
                os.fsync(f.fileno())
                count += 1
                if meter and not smoke:
                    print(group, count, meter.attempts, meter.total, flush=True)
            finish = "complete"
        finally:
            save(
                folder / "usage.json",
                dict(
                    state=finish,
                    start=begin,
                    end=clock(),
                    completed=count,
                    blocked=meter.blocked if meter else None,
                    requests=meter.attempts if meter else 0,
                    tokens=meter.total if meter else 0,
                    raw_sha256=sha(out),
                ),
            )
    return rows(out)


class Stub:
    """Dev-only synthetic structured responses. No network transport."""

    async def generate(self, system, user):
        self.last_usage = dict(input_tokens=6, output_tokens=4)
        request_tokens.set(10)
        if system == INTENT:
            return render(dict(label="faq_policy", confidence=0.9, rationale="stub"))
        if system == ROUTE:
            return render(
                dict(complexity="single_hop", confidence=0.9, rationale="stub")
            )
        if system.startswith(CHECK):
            return render(dict(supported=True, complete=True, rationale="stub"))
        if system == SYSTEM:
            chunk = json.loads(
                next(line for line in user.splitlines() if line.startswith('{"id"'))
            )
            return render(
                dict(
                    answer=chunk["content"],
                    citation_chunk_ids=[chunk["id"]],
                    refused=False,
                )
            )
        raise ValueError("unexpected smoke request")


async def smoke(reranker):
    verify()
    with tempfile.TemporaryDirectory(dir=Path(".cache")) as tmp:
        a = await collect("intent", Stub(), smoke_dir=Path(tmp))
        b = await collect("generation", Stub(), reranker, Path(tmp))
        if (
            [r["trace"]["initial_source"] for r in a] != ["fast", "llm"]
            or [len(r["calls"]) for r in b] != [1, 4]
            or any(r["trace"]["failures"] or not r["context"] for r in b)
        ):
            raise RuntimeError("smoke failed")
        print(
            render(
                dict(
                    source="dev d004, two synthetic intent probes",
                    generation=[r["arm"] for r in b],
                    stub_calls=sum(len(r["calls"]) for r in a + b),
                    paid=0,
                )
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "freeze",
            "check",
            "rules",
            "live",
            "smoke",
            "score-intent",
            "blind",
            "score-generation",
        ],
        nargs="?",
        default="check",
    )
    p.add_argument("--group", choices=CAPS)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--reranker", default="BAAI/bge-reranker-base")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "rules":
        asyncio.run(collect("rules"))
    elif args.action == "smoke":
        Path(".cache").mkdir(exist_ok=True)
        asyncio.run(smoke(args.reranker))
    elif args.action == "live":
        if not args.group:
            p.error("live requires --group")
        verify()
        if MODEL != read(PLAN)["model"]:
            raise ValueError("model drift")
        env = (
            dotenv_values(args.env_file, interpolate=False)
            if args.env_file
            else os.environ
        )
        asyncio.run(
            collect(
                args.group,
                OpenAIResponses(env.get("OPENAI_API_KEY") or ""),
                args.reranker,
            )
        )
    elif args.action == "check":
        for group in ["rules", *CAPS]:
            report = status(group)
            report["remaining"] = len(report.pop("pending"))
            print(render(report))
    else:
        from .supplement_score import blind, score_generation, score_intent

        {
            "score-intent": score_intent,
            "blind": blind,
            "score-generation": score_generation,
        }[args.action]()


if __name__ == "__main__":
    main()
