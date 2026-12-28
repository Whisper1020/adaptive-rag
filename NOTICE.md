# 参考项目与复用范围

本项目基于 [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 的技术路线独立复现。参考版本为 [2a12a62](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8)。

[knowledge/](knowledge/) 中全部 39 篇 Markdown 演示政策原样取自该版本的 [knowledge 目录](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/knowledge)。示例回答仅用于测试。

[ingestion](src/adaptive_rag/ingestion/) 与 [retrieval](src/adaptive_rag/retrieval/) 参考并改写了上游 [app/retrieval](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval) 的文档分类、文本清理、滑动分窗、片段编号和多格式元素处理逻辑。保留上游的正文去重与本地 BGE 检索思路。解析回退、标题增强、父文档扩展、证据预算与引用约束见[架构说明](docs/architecture.md)。

Phase 2 参考同一版本 `app/retrieval/` 的分词、BM25、RRF、混合检索、改写与精排思路，以及 `app/agents/nodes/retrieval.py` 的跨查询去重顺序，适配自建的同步接口和追踪结构。使用上游 `eval/dataset/rag_eval.jsonl` 作外部评测输入，仓库保留自测指标、少量示例问题和 E 组生成的改写建议与排名记录，见[报告](docs/phase2.md)。

Phase 3 参考同一版本的 `app/agents/`、`app/retrieval/adaptive.py`、`app/retrieval/self_rag.py`、`app/guardrails/` 和 `app/prompts/`。沿用 14 个意图标签和五类策略，按本仓库的 Provider、证据预算与校验接口独立实现节点、条件边和反馈循环。评测使用上游 `eval/dataset/intent_100.jsonl` 及上述 RAG 样例，保留逐题指标、代表性问题和演示输出，见[Phase 3 报告](docs/phase3.md)。

Phase 4 参考同一版本 `app/tools/`、`app/repositories/`、`app/services/seed.py`、`app/services/chat_service.py`、`app/agents/nodes/` 和 `app/skills/` 的业务工具、演示商品与订单、规划执行和四类 Skill 设计。对照上游 `app/mcp/` 的仓库截单示例，客服时间以本仓库政策为准。自建实现使用本地 SQLite 持久化确认和审计，通过官方 Python SDK 进行标准 MCP stdio 通信。演示数据、脚本与模型输出仅用于[隔离验收](docs/phase4.md)。

Phase 5 参考同一版本的 `app/asgi.py`、`app/api/`、`app/services/container.py`、`app/services/chat_service.py`、`app/memory/`、`app/infra/` 和 `app/observability/` 的分层及工程方向。在本仓库独立实现 FastAPI、React 工作台、核验后分段输出、摘要检查点、确认回执、双模式部署与监控。向量对照沿用上游 65 题，保存本地测得的排名和耗时，见 [Phase 5 报告](docs/phase5.md)。

以上复用材料随附[原始 MIT 许可与版权声明](knowledge/LICENSE)。本仓库不分发模型权重、第三方解析工具或密钥。两个知识库中的 LICENSE 保留 JEen-wang 的原始署名及许可文本。本项目自建代码及文档采用 [MIT 许可](LICENSE)，署名 Whisper1020。复用部分保留上游版权声明。

Phase 6.1 将上述固定提交的 39 篇原始文档原样复制到 [knowledge_expanded](knowledge_expanded)，保留[上游许可](knowledge_expanded/LICENSE)。[历史回归题](eval/datasets/regression/rag_eval.jsonl) 来自同一提交的 eval/dataset/rag_eval.jsonl，原始许可见[版权声明](knowledge/LICENSE)。历史探针沿用或改写部分旧问题，仅作回归。上述文件和原始条款的规范化摘录均按原 MIT 许可保留来源。

另有 113 篇标明“模拟细则”的政策和 300 道候选问题由本项目基于现有业务设定、在 Codex 辅助下编写。未使用真实客户资料，未声称任何真实平台采用这些规则。模拟部分的原文、证据与回答仅供学习和离线验证，不能视为上游官方政策或已人工标注的数据。逐文档版本、来源和 SHA-256 见[清单](eval/manifests/lock.json)。
