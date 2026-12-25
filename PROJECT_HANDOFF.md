# Adaptive RAG 电商客服 · 技术交接

目标是用一个可复现的电商应用讲清检索、证据和业务执行的边界。Phase 1～5 和 6.1 已完成，6.4 已完成离线与真实模型小样本验收。补充评测已完成，当前版本正式开发结束。6.2、6.3 的全面优化暂缓。旧 Phase 1 交接快照已由本页更新，历史过程按 [路线图](docs/roadmap.md) 回看。

## 阅读顺序

| 要解释的能力 | 入口（相对 src/adaptive_rag） | 取舍 |
|---|---|---|
| 知识库和版本 | ingestion/、retrieval/ingest.py、infra/vector.py、services/container.py | 保留父文和稳定子块，按实际内容隔离索引 |
| 召回与证据 | pipeline.py、retrieval/hybrid.py、fusion.py、reranker.py、context.py | RRF 合并名次，精排只重排已有候选，父文只能补出同文条款 |
| 自适应 | agents/graph.py、intent.py、router.py、retrieval/self_rag.py、grading.py | LangGraph 控制节点和停止条件。多轮默认最多三轮，有依据的独立部分可在补检后保留 |
| 生成与可靠性 | generation/、guardrails/faithfulness.py | 引用编号、事实支持与完整性分开验证。只能纠错一次 |
| 业务权限 | agents/business.py、planner.py、executor.py、tools/、mcp/、services/actions.py | 模型提议计划，代码确定允许的操作。确认在图外完成 |
| Web 与持久化 | api/app.py、services/chat.py、sessions.py、repositories/、infra/cache.py、仓库 frontend/src/ | SSE 发送节点和分段结果，持久化会话与回执，缓存只存候选 |
| 独立评价 | evaluation/metrics.py、answers.py、final64.py、score64.py | 事实对应原文区间，引用只在实际可见集合内核验，区分检索和生成 |

建议现场演示 ORD10002。先查归属、签收和商品定制属性，再根据属性检索政策。七天无理由例外不排除质量问题，不能承诺退款。再用 ORD10003 演示提案、独立确认、重启和同一操作回放。见[演示脚本](docs/demo.md)和[架构](docs/architecture.md)。

## 最终结果与复盘重点

[指标总览](docs/resume-evaluation.md#当前版本指标总览)按样本和分母分开列出检索、生成、意图和工程结果。本轮复测 Python 373 项、前端 12 项通过。

- **检索与精排**　[6.1 的 185 题](eval/results/rc1/tables.md)上，Dense、RRF 混合、混合加精排的首位文档命中率分别为 92.97%、90.81%、94.59%。融合本身会改变排名，精排只能重排候选。同排名展开父文后，必要证据找齐的题数从 167 增至 181，平均上下文从约 616 增至 2,254 字符。
- **生成与证据**　证据覆盖看输入是否找齐，答案完整性看必要项是否答出，忠实度看已说出的陈述是否有当次证据支持。例如 t037 只答押金的内容有依据，但漏了扫码位置。[40 题配对](eval/results/resume_eval/generation/pairs.md)中 Advanced、Adaptive 的正确且完整率均为 32/34。Adaptive 在 t032、t037、t084 首轮父文就有补充条款，在 t152、t173 检索前误拒。行为达标 38/40，平均耗时和 Token 分别为固定组的 3.89 倍和 5.14 倍。尚不能证明 Self-RAG 反馈补检有独立、稳定的收益。
- **意图纠偏**　[140 题预测](eval/results/resume_eval/intent/pairs.md)中，规则组命中 52 题。完整组初判 139 题正确，包含 3 题快速规则。检查 [overlay](src/adaptive_rag/agents/intent.py) 对问候和排队语境的处理，9 道正确初判被覆盖。最终命中 130/140（92.86%），Macro-F1 为 0.9211，11 类召回率为 10/10。仅适用于本批模拟题。
- **评测入口**　[查重](src/adaptive_rag/evaluation/supplement_data.py) → [冻结抽样](src/adaptive_rag/evaluation/supplement_plan.py) → [采集与预算](src/adaptive_rag/evaluation/supplement.py) → [匿名评分及复算](src/adaptive_rag/evaluation/supplement_score.py)。日常复盘用[离线命令](eval/README.md#补充评测离线复核)，不要重采留出题。

## 历史阶段记录

- [扩充库与检索](docs/phase6.1.md) 从 39 篇、127 块扩至 152 篇、805 块，新增 100 Dev、200 Test。185 道含必要事实的 Test 上，固定精排前五覆盖全部事实 167 道，展开父文后 181 道。对应平均上下文 616 与 2,254 字符。
- [调整前的真实回答](docs/phase6.1-live.md) 在 8 道可完全回答的开发题上，固定组完整 5 道，自适应组 8 道。自适应组在两道部分可答题都丢失已知事实，平均耗时也从 3.22 秒增至 10.54 秒。不得外推为用户总体正确率。
- [Phase 6.4 工程验收](docs/phase6.4.md) 离线业务 13/13、22 次工具调用。双模式验证重启和回放，Python 357 项、前端 12 项。模拟业务和合成政策尚未获人工签收，身份映射、无独立认证的内部 Redis 和单 Worker 仅适合演示。

- [Phase 6.4 三组实测](docs/phase6.4-cases.md) 12 道分层留出题 × 3 个架构。9 道完全可答题上同时正确且完整为 7、8、9 道，平均单轮耗时为 2.28、2.39、10.71 秒。企业转账案例靠父文补足付款主体，跨境液体案例多两轮未找到统一限额。3 道针对性 Dev 复测中，2 道保留独立事实，1 道澄清范围仍有偏差。合计 100 次请求、90,528 Token。

## 复现与交接

```powershell
conda activate adaptive-rag-dev
python -m adaptive_rag --offline --knowledge knowledge_expanded --trace "NEW10 满多少能用？"
python -s -m adaptive_rag.evaluation.final64
python -s -m pytest -q
npm.cmd --prefix frontend test
```

首装、权重、Docker 和演示凭证见 [README](README.md)。默认评测命令只检查实验计划，离线复核已有评分用 python -s -m adaptive_rag.evaluation.score64。切勿覆盖 [6.1 记录](eval/results/live61/) 或重选留出题。后续可比较固定父文策略下反馈检索的增量、路由误判与轻量核验成本。上游参考版本和个人实现范围见 [NOTICE](NOTICE.md)。
