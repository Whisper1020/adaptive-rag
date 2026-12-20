# 电商客服的三条主链路

```mermaid
flowchart TD
  subgraph Ingest["知识库构建 · 每次应用启动"]
    P["指定目录"] --> L["解析 → Document 和 Chunk → 去重"]
    L --> F["内容指纹"]
    L --> D["BGE 批量编码 → NumPy 或 Qdrant"]
    L --> K["BM25 词项索引"]
    F --> KEY["集合名和缓存版本"]
  end
  subgraph QA["在线问答"]
    U["FastAPI 请求与会话解析"] --> G["LangGraph · 护栏、分类和路由"]
    G --> S["单轮或多轮"]
    S --> R["混合召回 → RRF → 精排"]
    D --> R
    K --> R
    R --> B["预算内子块或父文"]
    B -->|单轮| A["生成与引用检查"]
    B -->|多轮| E{"证据覆盖"}
    E -->|缺证且可补检| FQ["按缺口生成反馈查询"]
    FQ --> R
    E -->|充分或可独立部分作答| A
    E -->|没有独立依据| N["澄清或拒答"]
    A --> V["核验 → 必要时一次纠错及复核"]
    G --> X["直接答复或拒答"]
  end
  subgraph Biz["业务请求与独立确认"]
    G --> T["Agent · 规划、校验、执行"]
    T --> O["订单、商品与 MCP 工具"]
    T --> Q["政策搜索工具"]
    O --> J["只读事实与政策联合回答"]
    Q --> J
    T --> H["写提案 → 卡片"]
    H --> C["确认 API → 重新验证身份、状态和期限"]
    C --> W["SQLite 或 PostgreSQL 事务 · 业务写入、幂等、审计与回执"]
  end
```

**版本与隔离。** CLI 用 `--knowledge`，FastAPI 和 Compose 用 `KNOWLEDGE_DIR`。V1 选 knowledge，V2 RC1 选 knowledge_expanded。内置版本由 [corpus_info](../src/adaptive_rag/infra/vector.py) 对实际有序块内容求指纹识别，改名不影响识别，内容变化标作 custom。CLI 向 stderr 打印索引策略，自适应 CLI 按需加载索引。服务预建索引并在 indexes 事件、ready 和 capabilities 返回版本、文档数、子块数、向量点数及实际后端。切换需重启服务。指纹不替代模型或索引版本，Qdrant 集合还绑定向量维数与矩阵，候选缓存还绑定模型、矩阵和检索配置。查看 [V2 → V1 → V2 验证](phase6.4.md)。

**共享检索的边界。** [业务政策工具](../src/adaptive_rag/tools/factory.py) 调用 RAGPipeline.retrieve 并关闭前置改写，返回政策片段给业务分支。它跳过问答图的反馈循环。[执行器](../src/adaptive_rag/agents/executor.py) 仅在已查到定制商品时为查询补充该属性。只读工具直接返回，写操作生成提案。服务端[候选缓存](../src/adaptive_rag/infra/cache.py)在混合召回前尝试读取，命中时跳过双路召回与融合，精排仍执行。Self-RAG 指基于现有模型和规则实现的反馈流程，未训练专用模型。

**缺证的分支。** [分类及规则覆盖](../src/adaptive_rag/agents/intent.py) 与会话补全共同识别客服使用说明和排队规则，避免误继承历史订单。显式订单操作、交接请求及越权检查继续走现有边界。没有实时排队人数查询工具。模糊功能问题应先确认具体功能，离线模式只展示摘录。

[证据评估](../src/adaptive_rag/retrieval/grading.py) 在完整性之外允许报告 independent_ids 和 missing_aspect。仅相关、未知前提或无可见支持时不接受独立证据。多轮仍先补检，停止时仅接受针对相同可见上下文的有效评价。部分回答要引用独立证据，核验为 supported、complete 且明确确认 gap_acknowledged。这里 complete 表示已逐项处理，明确说明未知的信息不算无依据断言。评测端仍按必要事实逐项检查。语义判断依赖模型，程序只能验证字段、编号和流程，不能证明判断一定正确。业务权限、写入条件和独立确认不依赖这些分数。

## Phase 6.1 的离线评测边界

下图是独立评测路径，应用与 LangGraph 不加载标准答案或规则表。默认线上入口和历史检索对照仍读 V1。本地演示和独立评测均可显式选择 V2。

```mermaid
flowchart LR
    KB["V1 或 V2 政策"] --> Load["原加载器与索引"]
    Load --> Pipe["原 RAGPipeline"]
    Q["隔离数据集"] -->|仅传问题| Pipe
    Pipe --> Rank["原始候选与前五名"]
    Rank --> Child["子块预算"]
    Rank --> Parent["D 组相同命中展开父文"]
    Child --> Snap["保存排名、可见 ID、内容哈希和时间"]
    Parent --> Snap
    KB --> Map["规范化原文与子块区间映射"]
    Q -->|标注仅给离线评价| Score["证据覆盖与分阶段归因"]
    Map --> Score
    Snap --> Score
    Fixture["冻结回答与实际可见材料样例"] --> Judge["独立答案评价接口"]
    Q --> Judge
```

[capture.py](../src/adaptive_rag/evaluation/capture.py) 将推理与计分分离。[metrics.py](../src/adaptive_rag/evaluation/metrics.py) 检查证据跨度是否被同一文档章节下可见块的并集完整覆盖，再对一个事实的多个证据组合按组内与、组间或计算。[analyse.py](../src/adaptive_rag/evaluation/analyse.py) 可反复读取同一批 trace，无需重新推理。[answers.py](../src/adaptive_rag/evaluation/answers.py) 不使用图内核验结论评分。详见[阶段报告](phase6.1.md)。

[真实小样本采集](../src/adaptive_rag/evaluation/live.py) 仅把预选 Dev 问题传入两条现有问答链路。模型适配器外层在每次请求前预留预算，用量未知即停止。原始模型返回、检索轨迹和最终回答分开保存。[离线复核](../src/adaptive_rag/evaluation/review_live.py) 读取冻结记录，分别测量检索、生成可见内容与实际引用。图在生成前拒答时，即使已检索，也不把检索结果计作生成输入。详见[真实对照](phase6.1-live.md)。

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
    Biz -->|政策工具| Search["search_knowledge · 直接调用检索管线"]
    Search --> Joint["政策片段与工具结果联合回答"]
    Tool --> Joint
    Retrieval --> Hybrid[NumPy 或 Qdrant + BM25 + RRF]
    Hybrid --> Cache["进程内存或 Redis · 仅缓存可复用的融合候选"]
    Cache --> Rank["精排与证据预算"]
    HTTP -.-> Limit["进程内存或 Redis 限流"]
    Rank --> Check[在线生成与核验 / 离线原文]
    Direct --> Save[持久化最终回答]
    Joint --> Save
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
