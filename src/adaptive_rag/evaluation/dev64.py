"""Local model regression probes. No OpenAI client or Test questions."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.config import Settings
from adaptive_rag.infra.vector import corpus_info
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus

from . import NEW, E, read, rows, save


class Replay:
    model_name = "recorded_or_scripted"

    def __init__(self, replies):
        self.replies = iter(replies)

    async def generate(self, system, user):
        reply = next(self.replies)
        return (
            reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        )


async def run(tmp, ranker):
    corpus = load_corpus(NEW)
    cfg = Settings.adaptive(business_db_path=tmp / "dev.db", reranker_model=ranker)
    scorer = CrossEncoderScorer(replace(cfg, offline=True))
    scorer.load()
    graph = AdaptiveRAG(corpus, BGE(offline=True), settings=cfg, scorer=scorer)
    fixed = graph.retrieval().pipeline
    report = dict(
        corpus=corpus_info(corpus),
        paid_requests=0,
        mode="local BGE and ranker, replay or scripted LLM",
        cases={},
    )
    old = {
        r["id"]: r
        for r in rows(E / "results/live61/pairs.jsonl")
        if r["arm"] == "Adaptive"
    }
    try:
        for k in ["d018", "d098", "d100", "d058"]:
            record = old[k]
            replies = [c["raw"] for c in record["calls"]]
            note = "historical responses"
            if k == "d018":
                grade = json.loads(replies[2])
                stored = record["trace"]["rounds"][0]["evidence_ids"]
                cid = next(i for i in stored if "直立存放" in corpus.chunks[i].content)
                replies[2] = dict(**grade, independent_ids=[cid])
                replies.extend(
                    [
                        dict(
                            answer="单独装入防漏袋并直立存放。根据本轮证据无法确认备用瓶容量。",
                            citation_chunk_ids=[cid],
                            refused=False,
                        ),
                        dict(supported=True, complete=True, gap_acknowledged=True),
                    ]
                )
                note = "historical intent, router, gap and rewrite; scripted independent ID, answer and check"
            if k in ("d098", "d100"):
                graph.retrieve_only = True
                note = "historical intent only; inspect corrected route and local retrieval, no generation"
                if k == "d100":
                    replies.append(
                        dict(relevant=True, sufficient=False, missing_aspect="当前人数")
                    )
                    replies.append(dict(queries=[]))
            graph.model = Replay(replies)
            r = await graph.ask(record["query"])
            graph.retrieve_only = False
            t = r.trace
            report["cases"][k] = dict(
                query=record["query"],
                note=note,
                previous=record["trace"]["refusal_reason"],
                strategy=t["strategy"],
                stop=t["stop_reason"],
                status=t["retrieval_status"],
                nodes=t["nodes"],
                failures=t["failures"],
                checks=t["checks"],
                ids=t["evidence_ids"],
                rounds=[
                    dict(
                        query=x["query"], grade=x["grade_status"], new=x["new_evidence"]
                    )
                    for x in t["rounds"]
                ],
                answer=r.answer.model_dump() if r.answer else None,
            )
            if k == "d058":
                assert (
                    r.context.text == record["context"]
                    and r.answer.model_dump() == record["answer"]
                )
            if k == "d018":
                assert t["retrieval_status"] == "partial" and not r.answer.refused
            assert t["strategy"] in {"single", "multi"}
        for k, q in [
            ("r034", "衣服洗了还能退吗尺码差多少算质量问题"),
            ("crack", "定制马克杯质量问题退货咨询，那如果有裂纹呢？"),
            ("SHIP0", "SHIP0 每月最多可以领取几次？"),
        ]:
            record = {}
            for mode in ["chunk", "parent"]:
                r = await fixed.ask(q, context_mode=mode)
                record[mode] = r.trace["evidence_ids"]
            report["cases"][k] = dict(query=q, note="retrieval only", **record)
        dest = E / "results/final64/dev.json"
        if dest.exists() and read(dest) != report:
            raise ValueError("different replay, preserve the recorded run")
        save(dest, report)
    finally:
        await graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", required=True)
    with TemporaryDirectory() as root:
        asyncio.run(run(Path(root), parser.parse_args().reranker))
