# 一条政策问答如何运行

固定流程从 [RAGPipeline.ask](../src/adaptive_rag/pipeline.py) 开始读。问题是「如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？」。要解释回答，依次核对检索器找到了哪些片段、模型实际看到了什么、最终引用了哪些条款。

```text
启动一次
  读取目录 → 解析与去重 → 按模式构建 BGE 矩阵、BM25 词项统计或两者
每次提问
  问题 → 可选改写 → 逐条 Dense / BM25 / RRF → 按 ID 合并 → 可选精排 → 前五子块
                           ↓
                按需补充同篇片段 → 证据预算
                           ↓
            OpenAI Responses → JSON 校验 → 过滤超出证据范围的引用
```

## 1. 从原始文件取得正文

[加载入口](../src/adaptive_rag/retrieval/ingest.py) 对目录第一层按文件名排序。隐藏文件、Word 临时文件、子目录和不支持的扩展名跳过。支持的文件解析出错会提示失败，避免无声丢失政策。

- [Markdown](../src/adaptive_rag/ingestion/parsers/markdown.py) 读取首个一级标题，按一至三级标题分节，节内按 500 字符分窗、相邻窗口重叠 60 字符。详见[切分导读](chunking.md)。
- [Unstructured](../src/adaptive_rag/ingestion/parsers/unstructured.py) 按需加载。DOCX 利用原生段落和表格。图片、无文本页或混合 PDF 使用 `hi_res`。每页都有文字时先尝试 `fast`。若提取异常、没有文本、标题占字符数至少一半，或连续标题中前一条像完整中文句子，则尝试 `hi_res`。这些启发式规则仍可能漏检或误判。
- 跳过页眉、页脚及分页符。按章节和页码分开合并正文，保留来源页码和元素类型。表格单独保存，有 HTML 时按行和单元格取文本，没有结构时保留提取结果，不推测列。图片 OCR 会清理汉字间的额外空格。多格式解析仅对部分连续数字做掩码，Markdown 不做脱敏。
- [Document 与 Chunk](../src/adaptive_rag/schemas/document.py) 分别保存父文档和可引用子块。片段 ID 在整库正文去重之前生成，正文完全重复时只索引第一个来源。

## 2. 从问题找到子块

[本地 BGE](../src/adaptive_rag/providers/embeddings.py) 默认在 CPU 上运行。内置政策形成 127 × 512 的 float32 矩阵。[VectorIndex](../src/adaptive_rag/retrieval/vector.py) 检查维度、有限值和零向量，归一化后通过矩阵点积计算余弦相似度。相同分数按原顺序返回。模型对超长输入截断，编码前给出警告。

构建索引和查询使用同一个模型。只对文档侧切换三种文本表示。一个交互进程只建一次索引，修改知识库后需重启。以上是默认 Dense 路径。Phase 2 保持该路径可复现，并加入下列选择。

- [Retriever](../src/adaptive_rag/retrieval/base.py) 要求同步 `search`。`Hit.source` 区分 dense、bm25、rrf 和 rerank。`build_index` 按配置构建索引。BM25 单路不加载向量模型。
- 可选 [QueryRewriter](../src/adaptive_rag/retrieval/query_rewrite.py) 保留原问题。每个问题独立取候选。[HybridRetriever](../src/adaptive_rag/retrieval/hybrid.py) 按 Dense、BM25 顺序召回，各取 8 个。按名次 [RRF 融合](../src/adaptive_rag/retrieval/fusion.py) 后保留 8 个。跨问题按首次命中去重。
- 可选 [CrossEncoderScorer](../src/adaptive_rag/providers/reranker.py) 用原问题与候选文本成对打分。精排失败保留合并顺序。最后才取 `top_k`。具体条件和真实推理对照见 [Phase 2](phase2.md)。
- `Result.trace` 记录执行问题、每路排名、合并来源、精排前后顺序、证据、耗时与降级。检索无匹配可返回空证据，两路异常会报错。

## 3. 从子块构造证据

[build_context](../src/adaptive_rag/retrieval/context.py) 默认保留命中子块。`parent` 模式先保留排序，再按父文档首次命中顺序补充同篇可检索子块。长于证据预算的文档仅补同章节同页的近邻。所有片段保留独立 ID。包含标题、章节、页码与正文的 JSON 行按字符计数，默认共用 4000 字符预算，包含换行符。放不下的整条跳过。该预算不含系统指令和用户问题，也不等价于模型 Token 数。

## 4. 从证据得到回答

[提示词](../src/adaptive_rag/generation/prompts.py) 将政策视为数据，要求说明不确定的条件。[Responses 适配器](../src/adaptive_rag/providers/openai.py) 使用固定官方端点，关闭重定向并指定 `store=false`。[回答解析](../src/adaptive_rag/generation/answer.py) 做严格字段校验。无证据时不发请求。无效 JSON、正常回答缺少引用、拒答附带引用或越界引用都会返回保守答复。网络或模型响应失败会报告错误。

引用存在性检查只能验证模型使用了允许的编号。条款能否支持具体结论仍需核对原文。例子和局限见[Phase 1 实测](phase1.md)。


## 5. 自适应流程

[CLI](../src/adaptive_rag/cli.py) 仅在指定 `--adaptive` 时构建 [AdaptiveRAG](../src/adaptive_rag/agents/graph.py)。图编译一次，每个请求只输入 user_query。护栏先检查输入，通过后分别判断用户想做什么和需要哪些证据。寒暄、纯订单查询、拒答均可绕过检索。

SINGLE 和 MULTI 复用上面的 `RAGPipeline.retrieve`、`build_context` 及答案校验。MULTI 交给 [SelfRAGLoop](../src/adaptive_rag/retrieval/self_rag.py) 累积候选，使用预算内证据判断是否继续。图中的 verify 节点检查答案，只有明确缺乏支持的草稿才能转到 correct，之后还需重新核验。

以新疆运费问题为例，命中包邮条款后展开同篇地区表，第一轮就能回答。离线只能展示证据和路径，无法给出模型充分性判断。详见[节点图与实测记录](phase3.md)。


## 6. 业务工具和确认

[BusinessAgent.run](../src/adaptive_rag/agents/business.py) 接管 AGENT 节点。身份来自运行配置。Skill 和显式请求限定可见工具，[Planner](../src/adaptive_rag/agents/planner.py) 提出静态计划，[Executor](../src/adaptive_rag/agents/executor.py) 独立校验并按预算顺序执行。模型不可用时，规则规划仍经过同一校验。

- 查询 ORD10001 的事实来自用户可见的本地订单。业务结果在 `trace.business` 中以 result_id 标识。
- ORD10002 的定制属性来自订单明细，退货规则来自 `search_knowledge` 调用的原有检索链路。业务事实和政策原文共同送入核验器，政策编号仍需通过引用校验。
- 取消 ORD10003 只生成持久化提案。确认命令独立调用 [ActionService.resolve](../src/adaptive_rag/services/actions.py)，重新核对身份、有效期、工具参数和当前状态，在同一事务中提交业务变更、回执、审计与操作状态。重复确认重放首次结果。

本地 MCP 使用官方 SDK 和标准输入输出，工具经过白名单、Schema 与风险检查。协议、数据表和异常处理见[Phase 4 报告](phase4.md)。

## 7. 从浏览器到持久化回执

```mermaid
flowchart TD
    UI[React 工作台] --> HTTP[FastAPI 认证、参数校验、限流]
    HTTP --> Chat[ChatService]
    Chat --> Session[Sessions 所有权、增量摘要、原始消息]
    Session --> Resolve[ModelContext 补全指代或请用户澄清]
    Resolve --> Graph[AdaptiveRAG 请求级状态]
    CLI[原 CLI] --> Graph
    Graph --> Direct[DIRECT / REFUSE]
    Graph --> Retrieval[SINGLE / MULTI]
    Graph --> Biz[AGENT 规划与执行]
    Biz --> Tool[模拟业务与只读 MCP]
    Biz -->|政策工具| Retrieval
    Retrieval --> Hybrid[NumPy 或 Qdrant + BM25 + RRF]
    Hybrid --> Cache[公共候选缓存]
    Cache --> Rank[精排与证据预算]
    Rank --> Check[在线生成与核验 / 离线原文]
    Direct --> Save[持久化最终回答]
    Tool --> Save
    Check --> Save
    Save --> Return[JSON 或 SSE 正文]
    Return --> UI
    HTTP -->|独立确认接口| Action[ActionService.resolve]
    Action --> DB[(SQLite 或 PostgreSQL)]
    Session --> DB
    Save --> DB
    Action -->|事务回执| UI
```

读图时注意三个时间点。缓存命中会跳过两路召回和融合，随后仍精排。SSE 的节点事件可在推理期间发送，正文必须等助手消息提交完成。写工具在对话阶段只创建提案，点击确认才另开事务，业务写入、操作状态、幂等记录、成功审计和会话回执一起提交。

CLI 的身份仍来自本地配置。服务端通过 [AppContainer](../src/adaptive_rag/services/container.py) 复用模型、索引、图、连接池和工具定义，通过 [Binding](../src/adaptive_rag/services/runtime.py) 把认证身份和进度回调传入当前请求。会话记录、图状态和实际送入模型的证据分开管理。部署、降级与验收见 [Phase 5](phase5.md)。

### 容器部署与恢复边界

两套 Compose 共用 [Dockerfile](../Dockerfile)。Node 构建的静态资源由同一 FastAPI 进程提供。应用以非 root 单 Worker 运行，启动时加载只读模型目录、构建 BM25 并初始化向量后端。关闭 LLM 时仍使用本地向量编码与精排，政策返回原文摘录，业务使用规则规划。MCP 使用应用容器内独立子进程和标准 stdio 协议。

| 职责 | [轻量](../compose.yaml) | [完整覆盖](../compose.full.yaml) |
|---|---|---|
| 会话、订单、提案、幂等、审计及回执 | SQLite，挂载到 /app/data | PostgreSQL 的 pg 卷。基础定义仍挂载 sqlite 卷，实际使用的数据库由 DATABASE_URL 决定 |
| 稠密召回 | 进程内 NumPy | 内网 Qdrant 的 vectors 卷，验收时设置 NUMPY_FALLBACK=0 |
| 公共候选与限流 | 进程内，重启丢失 | 内网 Redis，缓存和限流状态均不承担事务恢复 |
| 服务就绪 | /api/v1/ready | 依赖先通过 pg_isready、PING、/readyz，应用再检查自身就绪状态 |

重启后客户端用同一身份重新读会话。从库中取回的 pending 允许独立确认，已执行的 action_id 只重放原回执。恢复不依赖旧图状态、Redis 或模型再次规划。验收时联合检查 /api/v1/capabilities、请求日志、数据库事务、向量查询及 Redis 实际键，单看 ready 无法排除降级。

[服务观测](../src/adaptive_rag/api/metrics.py) 用 trace_id 和 request_id 关联 planner 事件。source 为 rules 时可表示主动离线运行，fallback 才代表模型规划失败后采用规则。reason 取自业务 trace 的 plan_error，仅保存校验代码或异常类型。Prometheus 按固定 planner_fallback 原因计数，详细原因留在日志中。SSE 首事件、首个正文片段和完成时刻分开记录。
