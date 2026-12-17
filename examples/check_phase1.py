"""Replay three public questions. Only --live contacts the official API."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import dotenv_values

from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.providers.openai import OpenAIResponses
from adaptive_rag.retrieval import load_corpus

ROOT = Path(__file__).resolve().parents[1]
Q = "如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？"
CASES = [
    ("chunk", Q),
    ("parent", Q),
    ("chunk", "包邮券 SHIP0 每个账号每月最多可以领取几张？"),
]


async def run(args):
    corpus = load_corpus(ROOT / "knowledge")
    model = None
    if args.live:
        key = os.getenv("OPENAI_API_KEY")
        if not key and args.env_file:
            key = dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY")
        model = OpenAIResponses(key or "")
    pipeline = RAGPipeline(corpus, BGE(offline=True), model)
    records = []
    for mode, query in CASES:
        before = model.total_tokens if model else 0
        result = await pipeline.ask(query, context_mode=mode)
        record = {
            "query": query,
            "mode": mode,
            "hits": [[h.chunk.chunk_id, round(h.score, 5)] for h in result.hits],
            "sent_ids": [c.chunk_id for c in result.context.evidence],
            "context_chars": len(result.context.text),
            "answer": result.answer.model_dump() if result.answer else None,
            "tokens": model.total_tokens - before if model else 0,
        }
        print(json.dumps(record, ensure_ascii=False), flush=True)
        records.append(record)
    if args.output:
        args.output.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    assert records[0]["hits"] == records[1]["hits"]
    assert "shipping_6c5f3232_00" in records[1]["sent_ids"]
    if model:
        for record in records[:2]:
            answer = record["answer"]
            assert not answer["refused"] and "8" in answer["answer"]
            assert answer["citation_chunk_ids"] and set(
                answer["citation_chunk_ids"]
            ) <= set(record["sent_ids"])
        assert (
            records[2]["answer"]["refused"]
            and not records[2]["answer"]["citation_chunk_ids"]
        )
        assert (
            "每月" in records[2]["answer"]["answer"]
            or "每个账号" in records[2]["answer"]["answer"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", action="store_true", help="向 OpenAI 发送三个演示请求，产生费用"
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output", type=Path)
    asyncio.run(run(parser.parse_args()))
