# Phase 5 服务化与系统工程

**Phase 5 最终验收通过。** 从 Phase 4 的 `02d4368` 增量开发。2026-12-20 在 Docker Desktop 实际构建、启动和重建了轻量与完整模式。两者均关闭 LLM，使用真实本地编码和精排模型。本次收尾未调用付费 API。第七节单列此前真实模型小样本的时限遗漏和规划回退，不能由容器离线测试推断这两项已解决。

| 证据 | 核对内容 |
|---|---|
| [最终回归与容器验收](phase5-docker.json) | 292 项 Python、12 项前端、两套后端、SSE、MCP、事务恢复、容器身份与清理 |
| [收尾前离线快照](phase5-offline.json) | 当时的 289 项 Python 测试、12 项前端测试、原检索、路由与业务基线 |
| [本机集成快照](phase5-integration.json) | 原生依赖、真实协议、重启、确认与两种故障回退，Docker 状态仅代表当时环境 |
| [真实模型验收](phase5-live.json) | 五组七轮对话、模型用量、自动核验与逐题复核 |
| [马克杯案例离线复盘](phase5-crack-review.json) | 两路候选与分数、融合、精排、最终证据和已保存的核验结论 |
| [向量逐题排名](phase5-vectors.json) | 每道题的两个 Top-5 列表、Hit、Recall、延迟、语料指纹 |
| [政策追问](phase5-policy.png) · [回执恢复](phase5-receipt.png) | Chrome 实际连接本机 FastAPI，账户与订单均为模拟数据 |

## 一、先跑起来

在仓库根目录打开 PowerShell。实测环境为 Conda `adaptive-rag-dev`、Python 3.12.16、Node.js 24.13.0、npm 11.6.2。Python 依赖见 [pyproject.toml](../pyproject.toml)，前端版本见 [package-lock.json](../frontend/package-lock.json)。第一次建环境参照 [README](../README.md)。

```powershell
conda activate adaptive-rag-dev
python -m pip install -e ".[dev,bge]"
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build

$demo = [guid]::NewGuid().ToString("N")
$other = [guid]::NewGuid().ToString("N")
$env:DEMO_TOKENS = (@{ $demo = "u_demo"; $other = "u_other" } | ConvertTo-Json -Compress)
$env:ENABLE_LLM = "0"
$env:ENABLE_MCP = "1"
$env:DATABASE_URL = "sqlite+aiosqlite:///./data/app.db"
$env:REDIS_URL = ""
$env:QDRANT_URL = ""
$env:EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
$env:RERANKER_MODEL = "BAAI/bge-reranker-base"
$demo
python -m uvicorn adaptive_rag.api.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

进入 [客服中心](http://127.0.0.1:8000/)，输入当前终端生成的 `$demo` 值，无需前缀。不要将凭证复制进仓库或截图。刷新网页需要重新登录，使用同一个映射身份即可恢复原会话。`u_demo` 可以查 ORD10001 至 ORD10006，ORD10007 属于 `u_other`。切换身份时用另一个凭证。服务仅供本地演示，同一身份的多个凭证可以访问这个身份的所有会话。

- 服务从本地缓存或模型目录加载权重。若模型未缓存，启动前将两个模型变量换成完整本地目录。本机精排使用已有的 `../phase0/models/bge-reranker-base`，该路径只用于本次验收。没有模型时查看 `/api/v1/capabilities` 的 `degraded`。可用词法检索时允许降级，缺少精排时保留融合顺序。
- 前端热更新可另开终端执行 `npm.cmd --prefix frontend run dev`。Vite 的 `/api` 代理指向 127.0.0.1:8000。正式静态资源由 FastAPI 挂载 `frontend/dist`，重新构建后再启动服务。
- [环境变量模板](../.env.example) 的 `DEMO_TOKENS` 默认为空映射，需配置后才能就绪。使用本地文件时在 Uvicorn 命令增加 `--env-file .env`，进程中已设置的同名变量优先。不要沿用真实业务库或把密钥放进 `VITE_*`。
- 若使用完整模式，启动前设置 `DATABASE_URL` 为专用 `postgresql+asyncpg` 数据库地址，`REDIS_URL` 和 `QDRANT_URL` 分别指向 Redis 与 Qdrant。本机使用回环地址的 15432、16379、16333 端口，测试结束已关闭。完整模式也使用同一个应用入口。

## 二、架构和请求路径

```mermaid
flowchart TD
    Web[React + TypeScript] -->|JSON / POST SSE| API[FastAPI 认证、校验、限流]
    API --> Chat[ChatService]
    Chat --> History[会话所有权、原始消息、摘要检查点]
    History --> Context[指代补全与澄清]
    Context --> Graph[共享 LangGraph，独立 AgentState]
    CLI[原 CLI] --> Graph
    Graph --> Direct[DIRECT / REFUSE]
    Graph --> RAG[SINGLE / MULTI]
    Graph --> Agent[AGENT 规划、执行、工具与 MCP]
    Agent -->|政策工具| RAG
    RAG --> Cache{公共候选命中}
    Cache -->|否| Search[BM25 + NumPy 或 Qdrant]
    Search --> Fuse[RRF 与完整候选缓存]
    Cache -->|是| Rank[精排与证据预算]
    Fuse --> Rank
    Rank --> Answer[在线核验与有限纠错 / 离线首条摘录]
    Direct --> Save[助手消息提交]
    Answer --> Save
    Agent --> Save
    Save --> Web
    API -->|确认或拒绝| Action[ActionService.resolve]
    History --> DB[(SQLite / PostgreSQL)]
    Save --> DB
    Action -->|变更、审计、回执同事务| DB
    Action --> Web
```

参考 [上游基准提交](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8) 的服务分层、记忆、缓存、可观测性与 React 技术方向。复用本仓库已有的图、Retriever、Provider、ToolRegistry、Repository 和 ActionService。独立实现的边界包括可信请求身份、核验后分段输出、按语料版本隔离的索引、进度断线后的提案找回、会话回执与写操作同事务。来源见 [NOTICE](../NOTICE.md)。

| 源码入口 | 职责与约束 |
|---|---|
| [api/app.py](../src/adaptive_rag/api/app.py) | `create_app`、`Trace`、`ChatStream`，校验、路由、异常、流式取消与资源生命周期 |
| [services/container.py](../src/adaptive_rag/services/container.py) | `ServiceConfig.env`、`AppContainer.start/close/capabilities`，启动时初始化本地模型与索引、连接池、工作流、工具和 MCP |
| [services/chat.py](../src/adaptive_rag/services/chat.py) · [runtime.py](../src/adaptive_rag/services/runtime.py) | `ChatService.prepare/ask/release` 与 `Binding`，同会话互斥、请求身份、进度回调和最终消息 |
| [sessions.py](../src/adaptive_rag/services/sessions.py) · [context.py](../src/adaptive_rag/services/context.py) | `Sessions.begin/history/confirm`、`ModelContext.resolve`、`Budgeted.generate` |
| [agents/graph.py](../src/adaptive_rag/agents/graph.py) · [business.py](../src/adaptive_rag/agents/business.py) | 继续用 `AdaptiveRAG.ask`，CLI 保留本地身份，Web 从请求绑定取身份 |
| [infra/vector.py](../src/adaptive_rag/infra/vector.py) · [cache.py](../src/adaptive_rag/infra/cache.py) | 双向量存储、缓存和限流。同一份 Corpus 供稠密索引、BM25 与父文档扩展使用 |
| [repositories/db.py](../src/adaptive_rag/repositories/db.py) · [history.py](../src/adaptive_rag/repositories/history.py) · [actions.py](../src/adaptive_rag/services/actions.py) | Alembic 初始化、ORM、事务与回执 |
| [frontend/src/App.tsx](../frontend/src/App.tsx) · [service.ts](../frontend/src/service.ts) | 演示登录、历史与操作卡片、fetch 流解码和停止 |
| [api/metrics.py](../src/adaptive_rag/api/metrics.py) | 应用独立的 Prometheus Registry、结构化日志和节点指标 |

### HTTP 契约

表中路径统一加 `/api/v1`，只有 `/metrics` 在根路径。可在 [Swagger UI](http://127.0.0.1:8000/docs) 查看请求模型。

| 方法与路径 | 说明 |
|---|---|
| GET `/health`、`/ready`、`/capabilities` | 存活、就绪、实际能力。无可用数据库、身份配置或可用检索后端时就绪返回 503。LLM 只检查配置 |
| POST `/sessions` | 创建服务端生成 ID 的会话，返回 201 |
| GET `/sessions?limit=20&offset=0` | 按更新时间、会话 ID 倒序，返回 `items` 和 `more` |
| GET `/sessions/{session_id}?limit=30` | 默认取最新一页，页内按消息编号升序。用 `before` 加当前最小消息编号向前翻页，两类分页上限均为 100 |
| POST `/chat`、`/chat/stream` | `message` 必填，长度 1 至 2000，可选 `session_id`。省略则新建，未知 ID 不会被自动采用 |
| POST `/actions/{action_id}/confirm` | 仅接收 `session_id` 和严格布尔 `confirm`，禁止从客户端替换工具或订单 |
| GET `/metrics` | Prometheus 文本。监控与健康接口仅供可信网络访问 |

业务请求携带 `Authorization: Bearer <演示凭证>`。错误包含 `error_code`、`message` 和 `trace_id`。401 身份无效，404 资源不可见，409 重叠对话或操作冲突，422 参数或预算错误，429 超限，502 上游生成或核验失败，503 依赖不可用，500 未预期异常。正常证据不足拒答通过 200 和 `refused` 表示。流开启后的故障只能在流内发送 `error`。

### 响应安全

1. 普通和 SSE 请求都调用 `ChatService.ask`。`started` 携带会话 ID、追踪 ID，`node` 只给阶段名。`ContextVar` 传递用户、会话、追踪标识与只读限制。数据库 Session 和工具结果按请求创建。模型推理、同步检索及 Redis 操作通过工作线程运行。
2. 在线路径沿用引用校验、忠实度、完整性与有限纠错。测试替身先返回错误的“99天”，再纠正为“清关通常3-7天。”，断言正文和历史均未出现废弃草稿。该例只验证流程。
3. 默认离线展示首个可见政策片段与引用，标记 `source=extract`。验收中，裂纹追问的第二条候选来自数码退货政策，直接并列会误导用户。调整只作用于离线展示，不改变召回、精排或在线核验。首条结果仍可能不相关或不完整。
4. 最终助手消息提交后才发每段至多 24 字符的 `token`，随后是完整 `answer`、`done`。这是核验或确定性处理后的分段传输。首个进度事件、首个正文片段和请求结束均单独计时，不能用其中任一项推断上游模型首次出字耗时。
5. 前端按 UTF-8 增量解码，跨包拼接、按事件 ID 去重，用完整回答覆盖临时拼接。异常断流或缺少终止事件时报错。停止会取消可取消的图任务并等待清理，已进入同步推理的线程可能完成当前计算。只保存已提交的历史，不补造回答。已落库的提案可由 `pending_actions` 找回。

## 三、会话、记忆与人工确认

- 数据库中的 `sessions`、`messages` 保留完整记录，`AgentState` 只服务一次图调用。`ModelContext` 读取已存摘要和未覆盖消息，提取商品与订单线索，生成 `resolved_query`。原文保存在 `original_query` 和用户消息正文。历史助手输出不会作为新证据或命令进入模型。原始问题先过护栏，补全后进图再次检查。涉及补全的业务请求强制只读。
- 当前采取可复现的规则补全与抽取式摘要。仅保存经过筛选的用户商品名和订单号线索，每类最多两个，足以标记歧义。识别范围见 `PRODUCT` 与 `ORDER`。没有自由文本长期记忆。多个对象时要求明确对象。独立的运费、优惠券等咨询优先保留原文。规则对未列出的商品、指代和跨话题切换仍可能漏判。
- 默认总预算 16,000，预留输出 1,600 和安全余量 512，可用估算输入 13,888。以 UTF-8 字节数加每段 16 的启发式开销估算，不等同模型精确 Token。每次模型调用前单独对完整系统提示和用户输入计费估算，包含该节点实际使用的查询、工具字段、政策或草稿。超预算阻止外发，避免截断关键证据而造成核验口径不一致。Phase 1 的默认 4,000 字符证据约束仍生效。
- `CONTEXT_THRESHOLDS` 默认 0.5、0.7、0.85。按可用输入占比保留最近 8、6、4 条消息。超过窗口时先确定旧前缀，85% 以上即使消息条数不多也尝试提前摘要。把上一份摘要与尚未覆盖的前缀合并，同步更新 `summary_through_message_id`。摘要失败保留原检查点，未能完整纳入历史时对依赖历史的问题请求澄清。原消息始终保留。
- 只在单 API 实例、单 Worker 内保证同会话对话互斥，重叠请求返回 409。不同会话可以并行。确认接口独立使用数据库锁和幂等记录。`ActionService.resolve` 按操作号读入原提案，检查用户、会话、指纹、过期时间和实时订单状态，无需再调 Planner。确认成功时业务变更、状态、幂等键、成功审计和会话回执在同一事务提交。`receipt_for` 唯一，重复确认返回 `replayed`。拒绝操作会记录拒绝回执。普通聊天中的“确认”“好的”只提示使用卡片。

### 多轮验收

下表是专项案例，未加入原 65 题。自动化测试见 [test_service.py](../tests/test_service.py)。测试替身用于控制模型输出，真实本地模型与浏览器验证单列。

| 场景 | 执行结果 | 证据类型 |
|---|---|---|
| 1 独立政策问题 | 定制马克杯命中定制商品无理由退货例外 | Chrome、真实本地 BGE |
| 2 省略商品 | “那如果有裂纹呢？”补成“定制马克杯质量问题退货咨询，那如果有裂纹呢？”并引用 `return_policy_2f2e66b9_02` | Chrome、PostgreSQL 历史与原文核对 |
| 3 唯一订单 | “现在能取消吗？”恢复 ORD10003，重新查询订单 | HTTP 与工具 |
| 4 两个订单 | 会话含 ORD10003 和 ORD10001 时返回澄清，无工具调用 | 自动化 |
| 5 状态变化 | 支付后改为已发货，追问读取新状态。浏览器取消后再查也返回已取消 | 自动化及浏览器 |
| 6 旧助手错误 | 注入错误金额和取消承诺，后续答案使用当前订单事实 | 自动化 |
| 7 长会话 | 原订单查询加 7 轮问候触发摘要，历史 16 条仍可读 | 自动化与真实 PostgreSQL |
| 8 重启续问 | Uvicorn 换进程后凭摘要恢复 ORD10001，查到已发货，历史增至 18 条 | 本机真实服务 |
| 9 用户隔离 | 另一身份不能读取会话、订单金额或确认提案 | 自动化 |
| 10 并发 | 同一会话重叠请求被拒，另一个会话可继续 | 服务层自动化 |
| 11 断线后确认 | 提案提交后中断流，未保存半成品助手消息，恢复提案并成功确认。浏览器另验证跨重启恢复卡片 | ASGI 断线模拟与真实浏览器 |
| 12 重复确认 | 同一操作重放首次回执，历史中只存在 1 条执行回执 | 自动化、真实 PostgreSQL 和 HTTP |
| 独立问题回归 | 查单后问新疆附加费、北京满额包邮，均保留原问，未触发查单 | 自动化 |

![实际界面中的定制商品两轮问答](phase5-policy.png)

![重新登录后恢复的已执行卡片、唯一回执与最新订单状态](phase5-receipt.png)

## 四、存储与降级的实际验收

**关系数据库。** `Database.initialize` 通过已有异步连接运行 Alembic，再幂等补齐缺失的模拟行。[001_demo](../src/adaptive_rag/repositories/migrations/versions/v001_demo.py) 接管原八张业务表，[002_history](../src/adaptive_rag/repositories/migrations/versions/v002_history.py) 新增会话和消息。SQLite 用 `BEGIN IMMEDIATE`，PostgreSQL 用事务级迁移锁和操作行、订单行的 `FOR UPDATE`。等待模型时不持有写事务。SQLite 旧表升级测试验证订单状态、未决提案和幂等记录被保留。两个后端各自初始化模拟数据，未实现跨库导入。

真实 PostgreSQL 19 在本机独立运行，迁移到 `002_history`。沿用 [test_transactions.py](../tests/test_transactions.py) 的所有断言，仅增加显式选择 PostgreSQL 的 fixture。16 项复测使用每例独立临时数据库，覆盖同 ID 重放与并发、不同 ID 抢同一退款、身份、过期、状态变化、业务写入或幂等或审计失败回滚。16 项是同组换后端复测，不能重复加到 Python 测试总数。会话回执写入失败的回滚另有 SQLite 测试。

**向量索引。** `NumpyVectorStore` 继承原 `VectorIndex`，`QdrantVectorStore` 以分块内容、模型标识、维度、向量矩阵确定集合版本。一个子块一个 UUIDv5 点，载荷保留原 chunk_id、document_id、parent_id、标题、正文、章节、序号与来源。同步 upsert 后核对维度、距离和点数，重复导入同一快照不会新增重复点。更新或删除文档后重建并使用新集合，旧集合不参与当前搜索，磁盘清理由维护者负责。当前规模每次启动重建本地矩阵，保留同版本 NumPy 回退。

实测 Qdrant Server 1.20.4，39 篇、127 子块、65 题，同一个 BGE-small-zh-v1.5、section、512 维、精确 Cosine、每题 Top-5。维度从实际矩阵读取。预热后交替执行两个后端，各自计入一次查询编码，远端还包括回环通信。只比较稠密检索，无 BM25、缓存或精排。Hit 按至少命中一个目标文档计，Recall 按命中目标文档比例逐题平均。

| 后端 | Hit@5 | Recall@5 | 平均 ms | 中位 ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| NumPy | 100% | 100% | 7.82 | 8.23 | 12.15 |
| Qdrant | 100% | 100% | 27.10 | 29.42 | 37.12 |

65/65 题的前五个子块 ID 及顺序完全一致。该数据量下 Qdrant 端到端开销更高，大规模表现待验证。真实服务器和嵌入模式分别检查了快照重复写入、维度变化、内容更新、删除和载荷字段。运行中 Qdrant 失败时优先回退同快照 NumPy，`NUMPY_FALLBACK=0` 则允许仅 BM25。两路均失败时返回检索故障。不可达地址实测了两种降级路径，双路故障用故障替身覆盖。

**缓存与限流。** 默认 TTL 60 秒，`CACHE_TTL=0` 关闭缓存。仅公共静态知识的双路完整 RRF 候选进入缓存。Key 哈希涵盖查询、候选数、语料版本、模型与检索参数。Value 仅为子块 ID 与有限数值分数的 JSON，读取时检查格式、重复、范围及本地存在性。涉及业务 Agent、会话补全、订单或识别出的私密标识时旁路。命中后仍做精排、构造证据和相应核验，不存工具响应、模型答案或历史。损坏或不可达按未命中继续。

真实 Redis 8.12.2 Windows 移植版验证首次未命中、重复命中、版本变化、TTL 失效和窗口恢复。单用户 1 秒限 3 次，12 次并发请求只放行 3 次。默认按用户每 60 秒 60 次，Redis 以服务器时间和 Lua 原子更新有序集合。故障时回退到进程内滑窗，本地计数不跨实例。不可达地址测试显示缓存关闭、限流 memory，仍能返回政策证据。

**观测。** 结构化日志按 request_id 和 trace_id 关联，响应头返回这两个标识。`/metrics` 覆盖 HTTP 次数、活跃数、耗时直方图、路由、轮数、工具、降级、缓存、事务、LLM 请求和已知 Token。`rag_checks_total` 按 faithfulness 和 completeness 分维度，`rag_refusals_total` 单独统计拒答。SSE 的 `sse_first_event`、`sse_first_answer_chunk`、`sse_complete` 与 HTTP 总耗时分别观察。标签不放用户、会话、查询或追踪编号。默认不记录原始问题、凭证、模型原文和完整订单响应。

## 五、回归与复现

运行环境与入口见第一节。以下命令不请求付费模型。`$dataset` 指向上游基准版本的外部文件，仅离线评测需要。示例预设上游放在自建仓库的同级 reference 目录下。精排模型变量应已指向可用的本地权重或已缓存的模型 ID。

```powershell
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
python -m adaptive_rag --adaptive --offline "你好"
python -m adaptive_rag --retrieve-only "定制商品退货"
New-Item -ItemType Directory -Force .cache | Out-Null
$dataset = "../reference/Adaptive-rag/eval/dataset/rag_eval.jsonl"
python examples/evaluate_retrieval.py $dataset --groups A B C D --reranker-model $env:RERANKER_MODEL --output .cache/phase5-retrieval.json
python examples/evaluate_adaptive.py --part routes --reranker-model $env:RERANKER_MODEL --output .cache/phase5-routes.json
python examples/evaluate_business.py --reranker-model $env:RERANKER_MODEL --output .cache/phase5-business.json
```

| 检查 | 实测结果与边界 |
|---|---|
| Python | 补齐 Planner 回退观测后全量 292 项通过，含原 265 项和新增 27 项。Ruff check、format --check（159 个文件）、pip check 通过 |
| React | 12 项 Vitest 通过，TypeScript 和 Vite 构建成功。覆盖 UTF-8 分片、合包、重复 ID、缺失终止、停止、认证、恢复、确认异常与状态 |
| CLI | 离线问候走 direct，定制退货检索首位是定制商品政策 |
| Phase 2 | A 稠密、B BM25、C 混合、D 混合精排，65 题首位命中依次 53、51、56、58。各组 counts 与历史记录相同，未调用 E 组 |
| Phase 3 | 20/20 路由符合预期。未复跑付费生成与纠错实验 |
| Phase 4 | 13/13 离线业务案例通过，计划、工具与参数均匹配，越权写入和重复写入均为 0。规则规划样本不代表真实 LLM 规划准确率 |
| MCP | 本地官方 SDK stdio 与独立进程通信。真实 HTTP 提问“仓库几点截单”经过 LangGraph、Planner、Executor 和 MCPToolProxy，返回模拟截单时间 16:00。业务内容为模拟数据 |

### 真实依赖专项复测

仅对隔离环境执行。配置 `REDIS_URL`、`QDRANT_URL` 为测试服务。`P5_TEST_POSTGRES` 需由终端环境提供，指向回环地址、独立实例的 `postgres` 维护库，使用 `postgresql+asyncpg` 格式并具备创建临时数据库权限。fixture 创建和删除本轮随机命名的测试库。Qdrant 测试会创建单独集合，建议使用临时数据卷。不要接入已有生产实例。

```powershell
if (-not $env:P5_TEST_POSTGRES) { throw "请先配置独立 PostgreSQL 测试实例" }
python -m pytest -q tests/test_transactions.py
Remove-Item Env:P5_TEST_POSTGRES
python tests/test_stores.py
python examples/compare_stores.py $dataset --endpoint $env:QDRANT_URL --output .cache/phase5-vectors.json
```

浏览器复验时，先查 ORD10003 并明确申请取消。看到卡片后停止服务，保留数据库和凭证映射，重启并登录，点击确认，再问“现在能取消吗”。核对已取消状态与唯一回执。已取消的订单不会被重新播种为已支付，再次从头演示请改用新的独立测试库。

## 六、Docker 部署

[Dockerfile](../Dockerfile) 先用 Node 24 构建前端，再用 Python 3.12 安装 CPU 依赖，以 UID 10001 运行单 Worker。[构建上下文](../.dockerignore) 只允许所需源码、知识库和构建文件。模型从只读卷挂载。`MODEL_DIR` 下需有 `bge-small-zh-v1.5` 和 `bge-reranker-base` 两个可由模型加载器直接读取的完整目录。先按第一节生成演示凭证，保留 `ENABLE_LLM=0`。数据库密码仅在完整模式设置，使用随机十六进制字符串并在重启时沿用。

```powershell
$env:MODEL_DIR = (Resolve-Path ./models).Path
docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml up --build -d
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ready
docker compose -f compose.yaml down

# 确保 POSTGRES_PASSWORD 已通过本地环境或 .env 提供
docker compose -f compose.yaml -f compose.full.yaml config --quiet
docker compose -f compose.yaml -f compose.full.yaml up --build -d
docker compose -f compose.yaml -f compose.full.yaml ps
Invoke-RestMethod http://127.0.0.1:8000/api/v1/capabilities
docker compose -f compose.yaml -f compose.full.yaml down
```

服务刚启动时需要等待模型和依赖就绪后再检查。保留命名卷可跨重启恢复业务与会话。

- [轻量](../compose.yaml) 使用 SQLite、NumPy、内存缓存和限流。检查 `database=sqlite`、`vector=numpy`、`cache=memory`。
- [完整](../compose.full.yaml) 作为覆盖文件启动 PostgreSQL 17、Redis 8、Qdrant 1.20.4。数据库和向量库各有数据卷，依赖只加入内部网络。仅应用端口绑定宿主 127.0.0.1。依赖健康检查分别使用 pg_isready、Redis PING 和 Qdrant readyz。要求 `database=postgresql`、`vector=qdrant`、`redis=ready`、`cache=redis`、`rate_limit=redis` 且 `degraded=[]`。仅看到 ready 为真不足以验收完整模式。

### 最终容器验收

Docker CLI 和 Engine 均为 29.10.2，Linux 容器，Compose v5.8.1。采用两个独立项目和空卷，避开本机 8000 及已有数据库。关闭 Compose 自动读取 .env，清空模型密钥，使用一次性演示凭证及数据库口令。两套都设置 `ENABLE_LLM=0`、`ENABLE_MCP=1`、`NUMPY_FALLBACK=0`。应用以 UID 10001 运行。核对容器内模型目录只读、LLM 密钥为空，两个应用均通过 pip check。

| 核验项 | 轻量 p5lightb3742 | 完整 p5fullb3742 |
|---|---|---|
| 构建和访问 | 独立构建 app，127.0.0.1 端口 18151 | 独立构建 app，127.0.0.1 端口 18152，三个依赖无宿主端口 |
| 业务存储 | 容器内只读 SQL 查询 SQLite 的 app.db | 在 db 容器内用 psql 查到 PostgreSQL 17.12 及完整事务记录。重建后 /app/data/app.db 不存在 |
| 向量检索 | 请求日志为 numpy | Qdrant 1.20.4，有 1 个集合、127 个 512 维向量。首轮验收中服务端收到 2 次 /points/query，重建后再次查到实请求 |
| 缓存与限流 | memory / memory | Redis 8.12.2，实查 1 个候选缓存键，剩余 57 秒，限流有序集合有 10 项。重建后新请求也写入限流键 |
| 服务健康 | 应用 healthy | app、db、redis、qdrant 全部 healthy |

两套均在首次启动、重启、保留卷重建后检查 health、ready、capabilities。每次均为 ready、degraded 为空、llm 为 disabled、mcp 为 ready，实际加载 bge-small-zh-v1.5 与 bge-reranker-base。完整模式还核对了 cache 和 rate_limit 均为 redis。没有观察到静默回退。

**端到端请求。** 两套模式分别从空会话开始，匿名读取会话返回 401。首页及构建产物均可访问。FastAPI 的 JSON 和 SSE 都走实际 HTTP。提问“定制马克杯支持七天无理由退货吗？”收到 started、节点事件、4 个正文片段、answer、done。拼接正文、最终答案、历史记录与 trace 对应，首条引用是定制商品条款。重复提问命中缓存，仍执行精排。裂纹追问补全了商品并旁路缓存。日志依次为 miss、hit、bypass。

注意离线样本的节点流出现 multi 和 refuse。缺少模型评分时，[ChatService](../src/adaptive_rag/services/chat.py) 在已有证据的情况下返回标记为“未进行模型核验”的首条政策摘录，source 为 extract。不能把节点名称直接计为用户收到拒答，也不能把摘录算作通过模型核验的答案。

“仓库几点截单”经业务图、规则 Planner、Executor 和 [MCPToolProxy](../src/adaptive_rag/mcp/client.py) 调用独立 stdio Server，工具 mcp_warehouse_cutoff 返回模拟时间 16:00。容器进程列表确认独立 Server 存在。两套均查询到演示订单 ORD10003 已支付未发货、79.00 元，提出取消后经独立确认接口显式提交 confirm=true。确认由验收客户端模拟人工点击。Chrome 在重建后登录两套工作台，均能看到离线标记、政策摘录、三个历史会话、已执行卡片和已取消状态。

### 恢复、观测与清理

| 两套独立数据库的实查结果 | 订单 | 待确认 | 幂等键 | 成功审计 | 会话回执 |
|---|---|---:|---:|---:|---:|
| 初始 | paid | 0 | 0 | 0 | 0 |
| 仅提案，重启前后相同 | paid | 1 | 0 | 0 | 0 |
| 首次确认 executed | cancelled | 0 | 1 | 1 | 1 |
| 保留卷重建，再确认 replayed | cancelled | 0 | 1 | 1 | 1 |

1. 轻量重启 app。完整先停 app，重启三个依赖，再等待所有服务就绪。容器 ID 未变、启动时间改变。核对政策历史、订单对话 4 条消息、原 trace 和待确认 action_id，再提交确认。
2. 使用 `up -d --no-build --force-recreate --wait` 重建全部容器，核对所有 ID 已变化。原卡片恢复为 executed，重复确认返回完全相同的回执。继续追问得到已取消，没有生成新提案。数据库迁移版本均为 002_history。重建后另用流式客户端逐事件读取政策问答，验证实际检索后端、精排和结束事件。
3. 核对应用结构化日志和 /metrics 的检索、缓存、工具、路由、SSE 首事件、首段正文、完成及事务状态。各进程的 executed 和 replayed 计数分别核对，重启后不累加旧进程计数。未发现模型调用、降级计数或测试凭证泄露。没有部署独立 Prometheus 抓取服务。
4. [详细记录](phase5-docker.json) 保留容器短 ID、启动时间、各项断言结果与资源快照。重建后单次采样应用内存约 839 / 877 MiB，不能当作峰值。两个应用均记录 shutdown complete，与 PostgreSQL、Redis 一样退出码为 0。Qdrant 收到 SIGTERM 后记录开始关闭，退出码 143，与 Docker 事件 signal=15 一致。五个容器均无 OOM，退出后 PID 为 0。
5. 仅对两个临时项目执行 `down --volumes --rmi local`。核对项目容器、网络、卷和应用镜像均无残留，两个端口均可重新绑定。保留依赖镜像和构建缓存。日常部署需保留数据卷，不要照搬验收清理命令。

**复现与限制。** 在上述启动命令中为每套模式指定不同的 `-p` 项目名，最后追加临时端口覆盖文件，例如 `services: {app: {ports: !override ["127.0.0.1:18151:8000"]}}`。完整模式改用 18152。先运行 `config --quiet` 和 `build app`，再执行 `up -d --no-build --wait`。各次重启保持项目、凭证及卷一致。Redis 日志提示未启用认证，已实查仅连接 internal 的 backend 网络。此配置用于隔离演示，未验证生产访问控制、多实例一致性、断电恢复或长期负载。

## 七、真实 LLM 小样本验收

**五组流程均跑通，逐题复核发现一处答复需要修正。** 经单独授权，使用官方 OpenAI Responses 的 `gpt-6.2-sol`，共 **24/40 次请求、14,892/80,000 Token**。每次响应的 `usage.total_tokens` 均可核对。剩余 16 次、65,108 Token 未使用。未为提高通过率重复采样。费用以账户实际结算为准。

[逐题回答、阶段调用和复核记录](phase5-live.json) · [验收脚本](../examples/evaluate_service.py)

### 运行范围

- 通过 FastAPI TestClient 进入真实认证、会话、LangGraph、官方模型、工具及持久化链路。运行在临时 SQLite、NumPy、内存缓存与限流上。本地加载 BGE-small-zh-v1.5 和 bge-reranker-base。真实付费请求未经过浏览器、Docker、PostgreSQL 或 MCP。此前的浏览器及完整基础设施记录仍单独保留。
- 3 轮 JSON、4 轮 SSE 全部 HTTP 200，7 轮均保存了与最终答复一致的助手消息，未拒答。4 轮 SSE 均核对 `started`、分段拼接结果、`answer`、`done` 和追踪标识。同步计时从发起应用内请求至读取完整响应，包含落库，不含启动、历史填充、独立确认和浏览器网络耗时。
- 3 轮政策回答由模型生成，3 轮订单事实由工具模板生成再送模型核验，1 轮提案使用确定性模板。前 6 轮自动核验均判定有依据且完整。提案没有运行回答核验器，改用数据库状态及回执断言。没有触发自纠错。配送问题虽走 MULTI，第一轮证据即获通过，不能据此评价补检收益。

| 组别与轮次 | 传输和策略 | 请求 | Token | 耗时 s | 对照结论 |
|---|---|---:|---:|---:|---|
| 1 新疆配送 | JSON · MULTI | 5 | 5,510 | 25.47 | 满 59 元免基础运费，新疆另收 8 元，包邮券不可抵扣。两个引用分别覆盖收费与地区 |
| 2a 定制马克杯 | SSE · SINGLE | 4 | 1,926 | 10.75 | 不支持七天无理由，破损等质量问题仍可申请退货 |
| 2b “那如果有裂纹呢？” | SSE · SINGLE | 4 | 2,003 | 11.19 | 正确恢复商品，能按到货破损申请退货。对时限与凭证的附加表述有误，详见下文 |
| 3a 查 ORD10003 | JSON · AGENT | 3 | 1,481 | 7.32 | 已支付未发货、79 元、可申请取消，与模拟库一致 |
| 3b “现在能取消吗？” | SSE · AGENT | 3 | 1,402 | 8.02 | 恢复 ORD10003，回退到规则计划后重新调用 get_order。只查询，无写提案 |
| 4 摘要恢复后续问 | JSON · AGENT | 3 | 1,505 | 5.95 | 从摘要恢复 ORD10001，查得已发货、299 元、不可直接取消 |
| 5 明确取消 ORD10003 | SSE · AGENT | 2 | 1,065 | 4.55 | 生成待确认提案，确认前仍为已支付。独立确认后变为已取消，重放无重复写入 |

### 对照证据后的判断

**裂纹追问。** 实际答复提到“现有政策未明确马克杯质量退货的申请时限和凭证要求”。[退换货政策](../knowledge/return_policy.md) 的定制商品条款支持到货破损可退。其通用质量问题条款 `return_policy_2f2e66b9_03` 还明确要求签收后 15 日内提交凭证。因此，用户问的退货资格已得到回答，但额外的否定性表述容易使用户错过时限。可改为“如果到货时已有裂纹，可以按质量问题申请退货。请在签收后 15 日内提交凭证。”不能把数码品类的视频凭证要求推广到马克杯。

**离线定位。** 以原始实验记录的 `crack` 为依据，核对补全问题“定制马克杯质量问题退货咨询，那如果有裂纹呢？”。沿用 SINGLE、section、本地 BGE、原语料和原配置，用 [SelfRAGLoop.run](../src/adaptive_rag/retrieval/self_rag.py) 重建一次单轮检索。补全查询旁路共享缓存，未启用查询扩展。目标是 [通用质量条款](../knowledge/return_policy.md) `return_policy_2f2e66b9_03`。表中的排名从 1 开始，[逐层分数和编号](phase5-crack-review.json) 可供复核。

| 环节 | 证据 | 观察与判断 |
|---|---|---|
| Dense 与 BM25 | 本地重建 | 每路取 8 个候选，两路都未命中目标。仅为定位，用同一索引计算完整名次，向量第 33、BM25 第 9。扩大观察范围没有改变服务配置 |
| RRF 与合并 | 本地重建 | RRF 的 k 为 60，截取 8 项。只有一个查询，合并后仍为 8 项。目标在两路候选中已经缺失 |
| 精排 | 本地重建 | 对 8 项重排，定制商品条款排第 1。数码退货时效从融合第 8 升至第 2，属于其他品类。通用质量条款没有参与精排 |
| 最终上下文 | 本地重建 | 前 5 项依次是定制商品、数码时效、已过时效、七天无理由、影响二次销售。与第一次离线复核一致。SINGLE 使用子块，未展开同文其他章节，4,000 字符预算未跳过片段 |
| 答案与核验 | 原始付费记录 | 引用仅有 `return_policy_2f2e66b9_02`，引用校验 valid。核验器返回 supported、complete=true、无标记片段，未触发纠错。原记录未保存完整候选、输入上下文和核验理由 |

在可复现的链路中，最早可定位的缺口是两路首轮召回。精排和上下文截断均未丢弃目标。生成阶段还把“当前证据没有给出时限”扩大成“现有政策未明确”，核验未拦截该表述。即使本轮问题的核心退货资格回答正确，附加断言仍需单独核实。原请求没有逐层快照，不能把重建排名当作当时的观测值，也不能断言核验器接受该说法的内部原因。

**规划与写入。** 四个 AGENT 请求中 3 次采用模型计划，取消资格追问 1 次采用规则回退。该轮模型请求完成，未保留具体计划校验失败原因，不能推断是哪一步出错。最终结果只读且符合订单状态。真实提案调用 get_order 与 cancel_order，后者仅建立 pending。确认和重放均未调用模型，返回 executed 和 replayed，原回执一致，成功审计和会话回执各 1 条。

**回退追踪。** [Planner.plan](../src/adaptive_rag/agents/planner.py) 已返回受限的校验代码或异常类型，[BusinessAgent.run](../src/adaptive_rag/agents/business.py) 将其写入 `trace.business.plan_error`。本次只补齐 [API 观测层](../src/adaptive_rag/api/metrics.py)，记录带 trace_id、request_id、source 与 reason 的 planner 事件。只有 fallback 增加 `rag_degraded_total{reason="planner_fallback"}`，离线主动选择 rules 时 reason 为空。日志不输出计划参数、原始模型回复和异常文本。[离线测试](../tests/test_service.py) 分别注入无效 JSON、超时、模型擅自更换订单号，验证 ValidationError、TimeoutError 和 ungrounded_order，三例均只执行原订单查询。没有更改规划算法或给历史请求补写推测原因。

**摘要边界。** 本地查单后补入 7 轮问候，16 条消息的摘要检查点为 6，首轮订单号已不在近期窗口。关闭首个应用并以同库创建新应用，真实追问补全为“查询订单 ORD10001 的当前状态。现在这笔订单是什么状态？”历史增至 18 条。此项验证的是结构化摘要恢复与实时查询，未验证模型生成摘要。

### 复验与预算保护

```powershell
# 默认离线。使用本机已缓存的模型或指定本地权重路径
python examples/evaluate_service.py --reranker-model $env:RERANKER_MODEL
```

[脚本](../examples/evaluate_service.py) 只有显式 `--live` 才启用真实请求，凭证来自进程环境或 `--env-file` 指定的本地文件。当前授权对应的验收已经结束。脚本以 `.cache/phase5-live-ledger.jsonl` 记录请求前预留与响应后用量，缺少用量暂停。已存在本轮账本、运行结果或正式报告时拒绝重复付费。本次结束后仅在验收脚本补充 `evidence_ids` 和 `plan_error` 字段并离线验证，没有重发真实请求或回填模拟值。

`phase5-offline.json` 和 `phase5-integration.json` 中的零调用记录仅对应先前离线及本机基础设施验收。真实模型数据以 `phase5-live.json` 为准。默认服务配置仍关闭云端生成。后续在[既定优化计划](roadmap.md)内关注跨条款证据遗漏与规划回退，未改动业务逻辑或进入 Phase 6。
