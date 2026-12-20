"""Single-shot and interactive command line front end."""

import argparse
import asyncio
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy.exc import SQLAlchemyError

from .config import Settings
from .infra.vector import corpus_info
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
    parser.add_argument(
        "--business-db-path", type=Path, default=defaults.business_db_path
    )
    parser.add_argument("--demo-user", default=defaults.demo_user)
    parser.add_argument("--session-id", default=defaults.session_id)
    parser.add_argument("--max-plan-steps", type=int, default=defaults.max_plan_steps)
    parser.add_argument("--max-tool-calls", type=int, default=defaults.max_tool_calls)
    parser.add_argument(
        "--pending-action-ttl", type=int, default=defaults.pending_action_ttl
    )
    parser.add_argument(
        "--skills",
        action=argparse.BooleanOptionalAction,
        dest="skills_enabled",
        default=True,
    )
    parser.add_argument("--enable-mcp", action="store_true", dest="mcp_enabled")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--init-db", action="store_true")
    actions.add_argument("--confirm-action-id")
    actions.add_argument("--reject-action-id")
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
    if (
        args.init_db
        or args.confirm_action_id is not None
        or args.reject_action_id is not None
    ):
        if (
            args.question is not None
            or args.retrieve_only
            or args.confirm_action_id == ""
            or args.reject_action_id == ""
        ):
            parser.error("初始化和确认命令不能附带问题、替换参数或仅检索选项")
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
    if args.init_db or args.confirm_action_id or args.reject_action_id:
        from uuid import uuid4

        from .generation.business import ERRORS
        from .repositories.db import Database
        from .services.actions import ActionService
        from .tools.base import ToolContext

        async with Database(settings.business_db_path) as db:
            if args.init_db:
                print('{"initialized":true}' if args.json else "本地模拟业务库已就绪。")
                return
            ctx = ToolContext(settings.demo_user, settings.session_id, uuid4().hex)
            aid = args.confirm_action_id or args.reject_action_id
            result = await ActionService(db).resolve(
                ctx, aid, confirm=bool(args.confirm_action_id)
            )
            if args.json or args.trace:
                print(
                    json.dumps(
                        dict(
                            trace_id=ctx.trace_id,
                            action_id=aid,
                            **result.model_dump(mode="json"),
                        ),
                        ensure_ascii=False,
                    )
                )
            else:
                print(
                    ("已处理，重放首次回执。 " if result.replayed else "")
                    + result.output.get(
                        "message", ERRORS.get(result.error_code, "未完成操作。")
                    )
                )
            return 0 if result.success else 1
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
    print(
        json.dumps(
            dict(
                knowledge=corpus_info(corpus),
                retriever=settings.retriever,
                index="lazy" if args.adaptive else "local",
                rerank=settings.rerank,
            )
        ),
        file=sys.stderr,
    )
    if args.adaptive:
        from .agents.graph import AdaptiveRAG

        pipeline = AdaptiveRAG(
            corpus, model=model, settings=settings, retrieve_only=args.retrieve_only
        )
    else:
        encoder = BGE(offline=args.offline) if settings.retriever == "dense" else None
        pipeline = RAGPipeline(corpus, encoder, model, settings)
    try:
        await _questions(pipeline, args)
    finally:
        if args.adaptive:
            await pipeline.close()


async def _questions(pipeline, args):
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
        return asyncio.run(_run(args)) or 0
    except SQLAlchemyError:
        print("错误：本地业务数据库不可用，请核实状态。", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
