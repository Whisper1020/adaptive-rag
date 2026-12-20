# Phase 4 · 电商工具与 Agent-RAG

从 Phase 3 的 `d76c1ad` 增量开发。目标是让订单查询可查证、写请求可确认、重复确认可重放。全部业务数据仅存在本机演示库。没有接入支付平台、真实订单、物流或人工坐席，也没有实现登录认证、长期记忆、Web 服务或部署。

## 1. 从请求到回执

```mermaid
flowchart TD
    A[用户问题] --> G[guardrail]
    G -->|通过| I[classify]
    G -->|拦截| F[refuse]
    I --> R[route]
    R --> D[direct]
    R --> S[single]
    R --> M[multi]
    R --> F
    S --> V[沿用 Phase 3 证据与回答流程]
    M --> V
    R --> B[agent]
    B --> P[Skill 筛选与 Planner]
    P --> T{计划校验}
    T -->|不合格| L[规则重建后再校验或澄清]
    L -->|合法| E
    T -->|合法| E[Executor 逐步检查并执行]
    E --> K[业务查询或 MCP]
    E --> H[search_knowledge]
    K --> Z[业务事实与政策证据]
    H --> Z
    Z --> Y[模板或联合生成与核验]
    E -->|明确写请求且预检通过| W[(待确认记录)]
    W --> U[展示提案并结束本轮]
    J[独立确认或拒绝命令] --> Q[身份与会话校验]
    W --> Q
    Q -->|已成功| X[重放首次回执]
    Q -->|有效确认| C[重查状态并原子提交]
    Q -->|拒绝或过期| N[关闭提案]
    C --> O[确定性回执]
```

[AdaptiveRAG.agent](../src/adaptive_rag/agents/graph.py) 在原有 StateGraph 的 AGENT 节点内调用 [BusinessAgent.run](../src/adaptive_rag/agents/business.py)。图仍只接收问题。身份来自实例设置，索引按需复用，数据库与模型均不进入共享 State。图上的一个 agent 节点内部完成选 Skill、规划、校验、执行和回答，流程明细放在 `AgentState.business`。确认/拒绝走独立的可信入口，无需 Checkpointer、重新分类或模型授权。

普通政策问题仍走 SINGLE 或 MULTI。「退款规则是什么」与「我的退款到了吗」分别需要政策和个人数据。后者没有订单号时请求补充。固定 RAG 入口保持原行为。客服时间在 MCP 关闭时可以继续走普通政策检索。

## 2. 业务数据、边界与生命周期

[models.py](../src/adaptive_rag/repositories/models.py) 定义表，[Database.initialize 与 seed](../src/adaptive_rag/repositories/db.py) 创建表并补齐缺失的演示行，不重置已有状态。[Repository](../src/adaptive_rag/repositories/store.py) 负责参数化查询、订单归属、受理条件和业务更新。上层工具只消费结构化结果。金额为整数分，时间为 UTC Unix 秒，物流展示为带偏移的时间。SQLite 开启外键，NullPool 随会话释放连接。CLI 和评测结束时关闭引擎。独立 Python 调用方应在 finally 中 `await app.close()`。

| 表 | 关联与约束 |
|---|---|
| orders | order_id 主键，user_id 索引，状态枚举约束，金额非负，运单编号唯一 |
| order_items | 订单号与 SKU 联合主键，外键指向 orders 与 products，记录成交价、正数量与定制属性 |
| products | SKU 唯一，类别、价格、库存、关键词和描述。价格与库存非负 |
| refunds、returns | 各有独立业务单号，关联订单、原因、申请时间，当前仅支持 requested。每表对订单号唯一 |
| pending_actions | action_id 主键，绑定用户、会话、操作、原始规范化参数、风险、摘要、有效期、指纹和状态 |
| idempotency_keys | action_id 为主键兼外键，保存身份范围、指纹及首次成功业务回执 |
| audit_logs | 记录追踪号、模拟用户和会话、操作、业务对象、结果、确认和重放标记、错误类别、时间 |

演示商品为降噪耳机 Pro（SKU-HEADSET，299 元，42 件）、定制马克杯（SKU-MUG-CUSTOM，39 元，200 件）、纯棉 T 恤（SKU-TEE，79 元，0 件）。库存展示当前可售数量，历史订单不会反向修改库存。

| 模拟身份 | 初始订单 |
|---|---|
| u_demo | ORD10001 耳机已发货，ORD10002 定制杯已签收，ORD10003 T 恤已支付未发货 |
| u_demo | ORD10004 未支付，ORD10005 已取消，ORD10006 退款处理中且已有 RF-DEMO |
| u_other | ORD10007 已支付，仅该用户可查 |

**模拟交易规则**　取消限 created、paid 且无发货时间。退款申请限 paid、delivered，创建后订单为 refunding。退货申请限 delivered，创建后不直接改变签收状态。已有退货或退款记录时拒绝重复受理。申请只记录 requested，演示库没有审核、真实退款、退回资金、库存回补、按实际签收日计算售后窗口等流程。定制品可以提交申请供审核，提交不代表享有无理由退货资格。refunded 是预留状态。

## 3. 受控工具系统

[Tool、ToolContext、ToolResult、ToolRegistry](../src/adaptive_rag/tools/base.py) 与[工厂](../src/adaptive_rag/tools/factory.py)共用 Pydantic 严格参数模型。运行时上下文保存 user_id、session_id、trace_id、confirmed_action_id 和 idempotency_key。参数模型禁止额外字段，模型不能指定这些值。注册重名报错，未注册工具不能进入计划。外部交互还需通过来源及白名单检查。直接调用写工具的 run 或 execute 也不能执行业务变更。

| 工具 | 风险 | 事实来源与作用 |
|---|---|---|
| get_order | READ | 当前用户的订单状态、金额与可取消条件 |
| get_order_items | READ | 商品快照、数量和定制属性 |
| track_shipment | READ | 仅返回订单中已有的发货、签收时间和模拟运单 |
| get_refund_status | READ | 申请号与状态，明确区分无申请和已受理 |
| create_refund_request | DESTRUCTIVE | 提议创建退款申请 |
| create_return_request | WRITE | 提议创建退货申请 |
| cancel_order | DESTRUCTIVE | 提议取消未发货订单 |
| search_products | READ | 按名称、品类、标签、SKU 或描述搜索 |
| get_product_detail | READ | 商品价格、品类、库存与描述 |
| recommend_products | READ | 关键词筛选有货商品，按 SKU 稳定排序 |
| check_inventory | READ | 根据已存在 SKU 读取实际库存，0 件与未知商品分别返回 |
| get_coupon | READ | 按 NEW10 或 SHIP0 定位知识库片段 |
| get_warranty | READ | 先核实 SKU 及类别，再提取保修政策。无对应品类就说明未列明 |
| search_knowledge | READ | 复用 retrieve 与 Context Builder，返回 ID、来源及可见原文 |
| escalate_to_human | EXTERNAL | 仅返回模拟提示，无工单、无真实转接 |

[permissions.py](../src/adaptive_rag/tools/permissions.py) 将工具可见性、显式操作请求、风险、来源分开检查。订单访问始终由 Repository 复核所属用户。内部区分 absent、forbidden、state_conflict、数据库异常，对外其他用户订单与不存在订单均为 order_unavailable。CLI 的身份可手工更改，仅适合本机模拟，不能作为生产认证。

## 4. Skill、计划与两层降级

[SkillLoader 与 SkillMatcher](../src/adaptive_rag/skills/loader.py) 从安装包内[四份可信 JSON](../src/adaptive_rag/skills/definitions/)读取步骤、触发词、意图和工具集合。每次只向规划模型提供匹配流程以及与注册表相交的可用定义。用完整问题匹配后再参考意图。带订单号的商品明细优先归入订单流程。

| Skill | 专用能力 |
|---|---|
| order_tracking | 订单、明细、物流 |
| order_cancellation | 状态与取消提案 |
| return_handling | 订单、明细、退款状态与退货或退款提案 |
| product_recommend | 商品搜索、推荐、详情、库存与保修 |

另可加入政策检索、券规则和模拟转人工。未命中或关闭 Skill 时采用受控通用集合，不开放写操作。MCP 问题只暴露当前匹配的一个受信任工具。

1. [Planner.plan](../src/adaptive_rag/agents/planner.py) 先提取业务对象与最低任务需求。多个对象、多个写请求要求拆开。缺订单号或 SKU 时澄清。明确祈使句才允许提案，咨询、否定、仅提及售后不授权。用户理由以本次申请原话保存，演示时不要输入个人信息。
2. 在线使用现有 LanguageModel.generate 生成 AgentPlan。validate_plan 验证连续编号、工具唯一、参数 Schema、允许范围、对象是否来自原文、必要步骤与依赖、写步骤唯一且最后执行。是否检索以实际工具为准。范围有限，按静态顺序执行，不支持任意依赖图。
3. 规划降级时，记录模型异常或非法计划原因。基于同一问题和允许范围构造最小规则计划，再次校验。没有合法计划就停止。离线直接走规则。纯政策需求可使用 search_knowledge。
4. [Executor.run](../src/adaptive_rag/agents/executor.py) 再次检查计划和逐步权限，每次实际尝试都消耗预算。物流或明细失败允许补查订单，已有订单结果就复用。推荐失败允许改用搜索。失败与替代结果分开保留，只有受控的只读异常允许降级。越权、非法参数、写失败不换工具。计划和调用各默认最多 6 次。
5. [trace.business](../src/adaptive_rag/agents/business.py) 包含 skill、allowed_tools、plan_source、plan、plan_error、validated、tool_results、tool_call_count、execution_status、pending_action、business_sources、mcp、answer_source 和分段耗时。每个结果附独立 ID、步骤、来源、权限、错误码、降级来源和实际写入标记。全图节点、请求耗时、分阶段云端请求和用量沿用 Phase 3。

## 5. 为什么确认不能重新规划

[ActionService.propose / resolve](../src/adaptive_rag/services/actions.py) 把一次请求分为两个独立事务。第一次只做归属、状态和重复申请检查，写入 pending 与审计，展示操作摘要、订单号和运行时生成的 action_id。原始参数随提案保存，默认有效期 900 秒。等待期间没有数据库长事务。用户可退出进程后恢复。

```mermaid
stateDiagram-v2
    [*] --> pending : 预检通过
    pending --> rejected : 明确拒绝
    pending --> expired : 处理时超时
    pending --> invalidated : 业务状态已改变
    pending --> executed : 原子提交
    pending --> pending : 事务失败回滚
    executed --> executed : 同身份同参数重放
```

确认只接受操作 ID 和明确决定。运行时重新核对用户、会话和绑定内容，使用保存的工具名和参数。原始参数规范化后连同工具、用户和会话进行 SHA-256 摘要。相同 ID 内容不一致返回 idempotency_conflict。拒绝、超时或已关闭的操作不能重新执行。已提交的相同请求可直接重放已保存的回执。过期在处理时判定，无后台清理器。

SQLite 的 `BEGIN IMMEDIATE` 在读幂等键前获得写入权，两个独立连接的确认会串行检查。订单条件再次通过后，在同一事务写入业务状态、唯一幂等记录、执行状态和成功审计。提交成功后才返回回执。失败整体回滚，另尝试记录错误类别，审计不可用时不会虚构成功。不同 ID 还受订单状态、已有申请与唯一约束限制。此方案针对本地 SQLite，串行写入的吞吐量有限，摘要也不能保护已被恶意篡改的整套数据库。

## 6. MCP 与业务证据

[server.py](../src/adaptive_rag/mcp/server.py) 提供两个无参数只读工具。[client.py](../src/adaptive_rag/mcp/client.py) 用 SDK 的 stdio_client 与 ClientSession 拉起固定 Python 模块，初始化会话，调用 list_tools 后检查白名单、只读声明、输入结构和名称冲突。MCPToolProxy 保留发现的 Schema，仍受统一注册、参数和执行权限约束。每个相关请求在同一任务内打开和关闭会话及子进程，不接受模型指定的命令或网络地址。

| 工具 | 实际 stdio 调用结果 |
|---|---|
| mcp_store_hours | 北京时间 09:00–24:00，依据 [FAQ](../knowledge/faq.md) 和[人工时段](../knowledge/handoff_hours.md) |
| mcp_warehouse_cutoff | 北京时间 16:00，采用上游演示值。此前支付仅表示可能当日发货，知识库没有约定统一仓库截单时间 |

真实本地进程完成发现、注册、调用、退出，关闭后原代理不能继续成功调用。服务启动失败、超时、错误响应与异常断开另用故障替身验证。未开放公网或带副作用的 MCP 工具。

[业务回答](../src/adaptive_rag/generation/business.py) 将业务结果和政策编号分开。纯查询用模板绑定数据库事实，在线可用时调用扩展的 [FaithfulnessChecker](../src/adaptive_rag/guardrails/faithfulness.py) 检查事实与完整性。失败工具不作为成功事实。混合回答由模型综合成功结果与实际政策片段，复用 validate_answer 验证引用，再核对支持性和完整性。非法草稿、核验失败或模型不可用时退回模板与原文，标明来源，不把降级内容标成已通过模型核验。已提交的业务回执和待确认摘要始终由程序生成。

**联动实例**　用户问「ORD10002 还能七天无理由退货吗」。查询订单与明细后才知道它是定制马克杯，执行器据此在原问题前补入「定制商品」。search_knowledge 直接调用 Phase 2 的 RAGPipeline.retrieve，再构造预算内 Context，避免重新走路由。真实模型依据 `return_policy_2f2e66b9_02` 回答定制品不适用七天无理由，破损、错发或严重不符仍可申请。政策不能证明这笔订单已签收，签收状态由 get_order 提供。

## 7. 验收结果

### 7.1 本地真实组件与模拟业务

[离线逐题记录](phase4-offline.json)来自独立临时数据库、真实本地 BGE、BM25、RRF、Cross-Encoder 及两个标准 MCP 工具。13 个提问均为规则计划，规划工具顺序、实际工具顺序、必要参数与场景断言各 13/13，共 22 次工具尝试，远程请求 0 次。另对确认、拒绝和并发重放直接检验数据库，未把这些动作另算作模型规划题。收尾复跑仍为 13/13。

| 场景 | 实际核对 |
|---|---|
| ORD10001、明细、物流、库存 | 订单已发货，ORD10002 明细为定制马克杯，ORD10001 物流为已有的发货事件，SKU-TEE 库存 0 |
| 定制品政策 | 实际命中定制条款并保留引用。规则路径输出条件摘要与原文 |
| 他人订单与越权确认 | ORD10007 查询被拒绝，另一个用户确认取消时返回 action_unavailable，提案未被消费 |
| 咨询与请求取消 | 咨询只调用 get_order。明确请求才创建提案，ORD10003 仍为 paid。已发货的 ORD10001 在预检时被拒绝 |
| 拒绝退货 | ORD10002 提案改为 rejected，退货记录始终为 0 |
| 并发确认退款 | ORD10002 并发确认返回一次 executed、一次 replayed，同一申请号。退款总数从种子记录 1 增到 2，订单变为 refunding |
| 确认和重复取消 | ORD10003 从 paid 到 cancelled，第二次仅重放，数据库最终成功执行审计共两条，分别对应一次退款申请、一次取消 |
| 客服与仓库 | 均通过真实本机 MCP 发现并调用，结果见上节 |

在这些案例中，未确认的业务写入、越权成功和重复业务写入均为 **0**。提案与审计自身会写入数据库。上述结果仅覆盖已测场景，不构成生产环境安全保证。

### 7.2 官方 API 小样本

[真实模型逐题记录](phase4-live.json)单独使用新建的临时库。使用 gpt-6.2-sol，事先约定 3 题、累计最多 15 次请求。三题均直接使用模型计划，规划工具序列、实际调用序列、关键参数与业务检查各 3/3，无规划降级。实际共 6 次工具调用，9 次模型请求全部成功，5,684 tokens，未再发起其他付费测试。金额以官方账单为准。

| 问题 | 规划与回答 | 请求 / tokens | 端到端秒 |
|---|---|---:|---:|
| ORD10001 状态 | get_order，程序模板给出已发货与 299 元，真实模型核验支持且完整 | 3 / 1495 | 12.65 |
| ORD10002 七天无理由 | get_order → get_order_items → search_knowledge，模型联合生成，实际引用和核验均通过 | 4 / 3114 | 10.88 |
| 取消 ORD10003 | get_order → cancel_order，程序展示待确认提案。确认与重放没有再调用模型 | 2 / 1075 | 4.56 |

耗时含决策与工具阶段，不含共用预加载约 9.86 秒及后续独立确认。初始订单 paid，生成提案后成功业务写入 0 次，确认后为 cancelled、成功写入 1 次。云端验收之后做了本地边界调整，包括按真实工具归一化计划的 needs_retrieval 标记、核验不支持的纯工具回答时拒答、关闭 MCP 后的客服政策路由、故障审计和评测库隔离。保留当时模型输出和计时，未重新消耗付费额度。判断依据以实际工具调用为准。

### 7.3 回归与安装验证

- 基线 167 项通过。新增 98 项，最终 **265 passed，13.30 秒**。pip check、Ruff check、Ruff format --check、git diff --check 通过。Phase 3 原有 20 条离线路由复跑命中 20/20。旧版 [evaluate_adaptive.py](../examples/evaluate_adaptive.py) 已改为隔离业务数据库，历史评测文件未改。
- [事务测试](../tests/test_transactions.py) 验证两个引擎并发确认、不同提案重复申请、身份会话、状态改变、过期、参数冲突和重启。对业务写入、幂等落库和成功审计失败分别注入异常，验证订单仍为 paid、提案仍 pending、无新增申请、无成功幂等和成功审计。
- [业务测试](../tests/test_business.py) 覆盖工具、四类 Skill、不可信计划、只读降级、预算、混合回答、MCP 和离线隔离。[CLI 测试](../tests/test_business_cli.py) 覆盖初始化、拒绝、确认和重复确认。[原图测试](../tests/test_adaptive.py) 保留原路径，更新占位断言。
- 实际构建 wheel 后在临时目录安装，读取四份 JSON，分进程初始化、提案、确认、重复确认和查询，成功调用安装包内的 MCP 服务。测试未使用日常演示库。

### 7.4 最终收尾复核

- **完整 MCP 路径**　[离线记录](phase4-offline.json)中的 hours、cutoff 均由 [evaluate_business.py](../examples/evaluate_business.py) 调用 `app.ask`。另在临时库用运行时跟踪复核两题，均经过 `guardrail → classify → route → agent`，随后依次观察到 `Planner.plan → Executor.run → MCPToolProxy 内部 invoke → ClientSession.call_tool`。两题均由规则规划，真实本地 stdio 服务返回客服 09:00–24:00、仓库 16:00。记录中的 simulated 指业务数据为模拟值。
- **幂等与业务约束**　[事务测试](../tests/test_transactions.py)中，`test_restart_seed_and_replay` 检查重启后同一编号的重放与新提案被拒。`test_concurrent_separate_engines` 使用两个独立连接并发确认。相同编号时一个提交、一个重放且回执一致。不同编号指向同一订单时一个提交、另一个 invalidated，两种场景均只有一条该订单的退款记录。
- **验收后调整**　针对业务回答核验、关闭 MCP 后的路由、取消请求识别、只读范围、重启确认、并发与审计回滚等复跑 16 项相关测试，全部通过。另将[三份真实模型的已解析计划](phase4-live.json)按 JSON 重新输入当前 Planner，在临时 SQLite 中通过 Executor 执行，3/3 无需规则降级。工具顺序与参数均保留。联合题中 search_knowledge 的 needs_retrieval 从原记录的 false 归一为 true，仍检索到原引用。取消题止于 pending，订单仍为 paid。
- **复核范围**　回放使用已保存的结构化计划，未保存原始 API 响应包，无法据此衡量重新请求模型时的输出稳定性。收尾未调用付费 API，未改业务和测试代码。政策完整性、复杂任务规划准确率和业务 Agent 延迟已列入 [Phase 6 优化计划](roadmap.md#phase-6-优化计划)。

## 8. 运行与复现

在仓库根目录使用 PowerShell。现有 Python 3.12 的 adaptive-rag-dev 环境新增 [SQLAlchemy 2.0.59、aiosqlite 0.22.1、mcp 1.30.0](../pyproject.toml)。沿用 LangGraph 1.0.10、本地 BAAI/bge-small-zh-v1.5 和 BAAI/bge-reranker-base。全新环境先按 README 创建 Conda 环境。

```powershell
conda activate adaptive-rag-dev
python -m pip install -e ".[dev,bge]"
python -m pip check
python -m pytest -q -p no:cacheprovider --basetemp (Join-Path $env:TEMP ("rag-test-"+[guid]::NewGuid()))
python -m ruff check . --no-cache
python -m ruff format --check . --no-cache
```

[CLI](../src/adaptive_rag/cli.py) 示例使用新库，避免与日常状态混用。查询与确认共用同一组身份参数。若使用 Windows PowerShell，先设置控制台与 Python 的 UTF-8 编码。

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
$db = Join-Path $env:TEMP ("rag-demo-"+[guid]::NewGuid()+".sqlite3")
$scope = @("--business-db-path",$db,"--demo-user","u_demo","--session-id","example")
python -m adaptive_rag @scope --init-db
python -m adaptive_rag @scope --adaptive --offline --trace "查询 ORD10001 物流"
python -m adaptive_rag @scope --adaptive --offline "查询 SKU-TEE 库存"
python -m adaptive_rag @scope --adaptive --offline --enable-mcp "客服什么时候上班"
python -m adaptive_rag @scope --adaptive --offline --enable-mcp "仓库几点截单"
python -m adaptive_rag @scope --adaptive --offline "ORD10003 可以取消吗"
$p = python -m adaptive_rag @scope --adaptive --offline --json "帮我取消 ORD10003" | ConvertFrom-Json
$p.trace.business.pending_action
$id = $p.trace.business.pending_action.action_id
# 核对后仅选择确认或拒绝其中之一
# python -m adaptive_rag @scope --json --confirm-action-id $id
# python -m adaptive_rag @scope --json --reject-action-id $id
```

确认执行后再次使用同一确认命令查看 replayed。普通提问不能替代确认命令。默认库在用户主目录的 `.adaptive-rag/demo.sqlite3`，模拟身份默认为 u_demo / cli。可通过 --max-plan-steps、--max-tool-calls、--pending-action-ttl、--no-skills 调整行为。--retrieve-only 不允许提案。关闭 MCP 时不会启动子进程。默认不开启 --adaptive。

[验收脚本](../examples/evaluate_business.py) 自建临时库，拒绝覆盖已有结果。预先备齐本地模型，按实际位置替换重排目录。第二条业务脚本命令仅在重新获得授权并核对预算后使用，真实调用从 OPENAI_API_KEY 或 --env-file 获取凭据。共享账本 `.cache/phase4-requests.log` 默认累计上限 15，当前用过 9 次，剩余额度不足完整再跑一轮。该脚本按单进程设计，普通在线 CLI 不计入其上限。

```powershell
$ranker = "../phase0/models/bge-reranker-base"
python -m adaptive_rag @scope --adaptive --offline --reranker-model $ranker "ORD10002 还能七天无理由退货吗"
python examples/evaluate_business.py --reranker-model $ranker --output .cache/business-review.json
# python examples/evaluate_business.py --live --reranker-model $ranker --output .cache/business-live-review.json
```

## 9. 与上游的差异及后续边界

- 保留上游 Plan-and-Execute、工具名、四类 Skill 和模拟业务语义。基于自建 Provider 和 Pydantic 接口采用受限静态计划，模型建议需满足原问题授权和最低步骤。对缺少对象、含混表达和多项写请求优先澄清或仅查询。
- 持久化确认独立于聊天历史，以 action_id 范围、事务锁和业务唯一性共同处理重试。上游本地 MCP 借助字典演示，本项目实际运行标准 SDK 的本地只读 Server 和 Client。
- 仅支持内置演示商品、有限关键词、单对象流程与简单时间线。纯业务模板可能包含额外状态信息。严谨的自然语言意图识别、独立评审、生产认证、数据脱敏与高并发部署仍需单独验证。trace 含本次问题及模拟数据，仅限可信演示环境。
- 未进入 Phase 5。轻量模型、部分回答、Self-RAG 独立收益及扩大评测仍按[Phase 6 计划](roadmap.md#phase-6-优化计划)处理。
