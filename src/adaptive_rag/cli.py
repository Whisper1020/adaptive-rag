"""Single-shot and interactive command line front end."""

import argparse
import asyncio
import json
import os
import sys
from dataclasses import fields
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
    parser.add_argument(
        "--adaptive", action="store_true", help="启用 LangGraph 路由与证据校验"
    )
    parser.add_argument("--max-retrieval-hops", type=int, default=3)
    parser.add_argument("--max-correction-attempts", type=int, default=1)
    parser.add_argument("--multi-context", choices=["chunk", "parent"])
    defaults = Settings()
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument(
        "--text-mode", choices=["body", "section", "full"], default=defaults.text_mode
    )
    parser.add_argument("--context", choices=["chunk", "parent"], default=None)
    parser.add_argument(
        "--max-context-chars", type=int, default=defaults.max_context_chars
    )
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
    parser.add_argument(
        "--retriever", choices=["dense", "bm25", "hybrid"], default=None
    )
    parser.add_argument("--recall-k", type=int, default=defaults.recall_k)
    parser.add_argument("--rrf-k", type=int, default=defaults.rrf_k)
    parser.add_argument("--bm25-k1", type=float, default=defaults.bm25_k1)
    parser.add_argument("--bm25-b", type=float, default=defaults.bm25_b)
    parser.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="在线问答时额外调用模型改写。离线和仅检索模式不请求云端",
    )
    parser.add_argument("--max-queries", type=int, default=defaults.max_queries)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reranker-model", default=defaults.reranker_model)
    parser.add_argument("--reranker-device", default=defaults.reranker_device)
    parser.add_argument(
        "--reranker-batch-size", type=int, default=defaults.reranker_batch_size
    )
    parser.add_argument(
        "--reranker-max-length", type=int, default=defaults.reranker_max_length
    )
    args = parser.parse_args()
    active = Settings.adaptive() if args.adaptive else defaults
    args.retriever = args.retriever or active.retriever
    if args.rerank is None:
        args.rerank = active.rerank
    args.multi_context = args.multi_context or args.context or active.multi_context
    args.context = args.context or active.context
    return args


def _display(result: Result, args: argparse.Namespace) -> None:
    if args.json:
        print(
            json.dumps(
                {
                    "hits": [
                        dict(
                            id=h.chunk.chunk_id,
                            rank=h.rank,
                            score=h.score,
                            source=h.source,
                        )
                        for h in result.hits
                    ],
                    "trace": result.trace,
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
    if args.trace:
        print(json.dumps(result.trace, ensure_ascii=False, indent=2))
    elif result.trace["failures"]:
        print("降级", *result.trace["failures"], file=sys.stderr)
    if args.adaptive and not args.trace:
        print(
            "路径",
            " → ".join(result.trace["nodes"]),
            result.trace["refusal_reason"] or "",
        )
    if args.trace or result.answer is None:
        for hit in result.hits:
            print(
                f"{hit.rank}. {hit.source} {hit.score:.4f} [{hit.chunk.chunk_id}] {hit.chunk.section}"
            )
        print("实际证据")
        print(result.context.text or "（无）")
    if result.answer is not None:
        print(result.answer.answer)
        for c in result.citations:
            page = f" 第 {c.page} 页" if c.page else ""
            print(f"[{c.chunk_id}] {c.source}{page} / {c.section}")


async def _run(args: argparse.Namespace):
    settings = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    model = None
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["AUTO_DOWNLOAD_NLTK"] = "False"
    elif not args.retrieve_only:
        key = os.getenv("OPENAI_API_KEY")
        if not key and args.env_file:
            key = dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY")
        if key or not args.adaptive:
            model = OpenAIResponses(key or "")
    corpus = load_corpus(args.knowledge)
    if args.adaptive:
        from .agents.graph import AdaptiveRAG

        pipeline = AdaptiveRAG(
            corpus, model=model, settings=settings, retrieve_only=args.retrieve_only
        )
    else:
        encoder = BGE(offline=args.offline) if settings.retriever == "dense" else None
        pipeline = RAGPipeline(corpus, encoder, model, settings)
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
