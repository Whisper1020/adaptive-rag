"""Single-shot and interactive command line front end."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from .config import Settings
from .pipeline import RAGPipeline, Result
from .providers.embeddings import BGE
from .providers.openai import OpenAIResponses
from .retrieval import load_corpus


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="电商政策问答。默认将问题及选中的证据发给 OpenAI。"
    )
    parser.add_argument(
        "question", nargs="?", help="省略时进入交互模式，输入 /quit 退出"
    )
    parser.add_argument("--knowledge", type=Path, default=Path("knowledge"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--text-mode", choices=["body", "section", "full"], default="section"
    )
    parser.add_argument("--context", choices=["chunk", "parent"], default="chunk")
    parser.add_argument("--max-context-chars", type=int, default=4000)
    parser.add_argument(
        "--retrieve-only", action="store_true", help="仅执行本地检索，显示证据"
    )
    parser.add_argument(
        "--offline", action="store_true", help="只用本地缓存，禁止模型下载和云端问答"
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help="仅从指定文件读取 OPENAI_API_KEY，优先使用进程环境",
    )
    parser.add_argument("--trace", action="store_true", help="同时查看排名与实际证据")
    parser.add_argument(
        "--json", action="store_true", help="输出检索、证据及回答的 JSON"
    )
    return parser.parse_args()


def _display(result: Result, args: argparse.Namespace) -> None:
    if args.json:
        print(
            json.dumps(
                {
                    "hits": [
                        dict(id=h.chunk.chunk_id, rank=h.rank, score=h.score)
                        for h in result.hits
                    ],
                    "evidence": [
                        json.loads(line)
                        for line in result.context.text.split("\n")
                        if line
                    ],
                    "answer": result.answer.model_dump() if result.answer else None,
                    "citations": [
                        dict(
                            id=c.chunk_id,
                            source=c.source,
                            section=c.section,
                            page=c.page,
                        )
                        for c in result.citations
                    ],
                },
                ensure_ascii=False,
            )
        )
        return
    if args.trace or result.answer is None:
        for hit in result.hits:
            print(
                f"{hit.rank}. {hit.score:.4f} [{hit.chunk.chunk_id}] {hit.chunk.section}"
            )
        print("实际证据")
        print(result.context.text or "（无）")
    if result.answer is not None:
        print(result.answer.answer)
        for c in result.citations:
            page = f" 第 {c.page} 页" if c.page else ""
            print(f"[{c.chunk_id}] {c.source}{page} / {c.section}")


async def _run(args: argparse.Namespace):
    settings = Settings(
        args.top_k, args.text_mode, args.context, args.max_context_chars
    )
    model = None
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["AUTO_DOWNLOAD_NLTK"] = "False"
    elif not args.retrieve_only:
        key = os.getenv("OPENAI_API_KEY")
        if not key and args.env_file:
            key = dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY")
        model = OpenAIResponses(key or "")
    corpus = load_corpus(args.knowledge)
    pipeline = RAGPipeline(corpus, BGE(offline=args.offline), model, settings)
    if args.question is not None:
        _display(await pipeline.ask(args.question), args)
        return
    while True:
        try:
            query = input("" if args.json else "提问 > ").strip()
        except EOFError:
            return
        if query == "/quit":
            return
        if query:
            _display(await pipeline.ask(query), args)


def main() -> int:
    args = _args()
    try:
        asyncio.run(_run(args))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
