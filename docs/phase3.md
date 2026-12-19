# Phase 3 · Adaptive RAG 与 LangGraph 工作流

本阶段在 Phase 2 提交 `1baafb2` 上增加可选工作流。固定流程仍为默认入口。[全部评测原始记录](phase3/)分开保存了初测、调整后复测和受控用例。保留 [Phase 1](phase1.md) 和 [Phase 2 A～E](phase2.md) 的历史条件与结果。

**验收结论**　五种策略、反馈检索和一次纠错已贯通。167 个自动化测试通过，20 条离线策略与预期一致。官方 gpt-6.2-sol 小样本共 93 次请求。五题初测中，展开父文档补齐了两个具体缺口，但未观察到必须依靠补检才能答对的自然案例。自适应流程平均耗时从固定流程的 3.30 秒升到 13.44 秒。保持显式启用，暂不替换默认入口。业务工具、记忆、服务端和前端均未接入。

## 1. 一次请求经过哪些节点

```mermaid
flowchart TD
    start([START]) --> G[guardrail]
    G -->|拦截| F[refuse]
    G -->|通过| I[classify]
    I --> R[route]
    R --> D[direct]
    R --> A[agent]
    R -->|超范围| F
    R --> S[single]
    R --> M[multi · SelfRAGLoop]
    S -->|有证据| P[generate · 解析与引用校验]
    M -->|证据充分| P
    S -->|无证据或检索失败| F
    M -->|不足或不可用| F
    S -->|仅检索或离线且有证据| E([END])
    M -->|仅检索且评分充分| E
    P -->|合法草稿| V[verify]
    P -->|拒答或无效| F
    V -->|有依据且完整| E
    V -->|不支持且有次数| C[correct · 重新生成并校验引用]
    C -->|合法草稿| V
    C -->|失败| F
    V -->|不完整或不可用或次数耗尽| F
    F --> E
    D --> E
    A --> E
```

读代码时先看 [CLI](../src/adaptive_rag/cli.py) 的 `_run`，再看 [graph.py](../src/adaptive_rag/agents/graph.py) 的 `AdaptiveRAG.ask` 和 `build_graph`。构造时注入 Corpus、Embedder、LanguageModel、检索器和重排器。图编译一次，首次需要检索时在锁内初始化并复用索引。阻塞索引构建、检索与重排经 `asyncio.to_thread` 运行。普通边表示确定的下一步，条件边读取节点更新后的字段选择分支。

[AgentInput 与 AgentState](../src/adaptive_rag/agents/state.py) 使用 TypedDict。直接调用 `await app.graph.ainvoke({"user_query": q})` 得到状态，业务入口 `await app.ask(q)` 则封装为原有的 Result。图入口只接收问题，guardrail 为每次请求创建独立 ID、容器和计数器，外部传入的旧状态不能跳过校验。节点返回增量更新，默认覆盖字段，列表的追加或去重由所属模块显式管理。无 Checkpointer，不保留上次对话。

| 状态字段 | 谁写入，谁读取 |
|---|---|
| user_query、trace_id、nodes、latency、calls、failures | 入口与节点包装器记录请求及阶段开销，ask 汇总 |
| intent、classification、complexity、routing、strategy | classify 给出初判和纠偏，route 决定需要何种能力 |
| hits、rounds、context、retrieval_status、stop_reason | single 或 multi 产出，generate、verify、correct 复用同一份实际证据 |
| draft、validations、check、checks、attempts、self_corrected | 生成、核验和纠错之间的内部数据，正常 trace 只保留判定摘要 |
| answer、refusal_reason | 通过校验后的回答、固定提示或拒答，Result.citations 由实际证据解析 |

传给模型的只有当前任务所需的输入。原始问题、证据和草稿均作为数据处理。调试 trace 含问题和政策原文，应按数据敏感性管理。

## 2. 意图与策略分开决策

[guardrail](../src/adaptive_rag/guardrails/injection.py) 检查空值、控制字符、长度、明显指令注入、索取内部指令和其他用户信息等。命中后直接拒答，跳过分类、检索和模型调用。「忽略优惠券还能包邮吗」等正常表达允许进入业务流程。这一层仅覆盖显式模式，仍可能漏判或误判，也不具备真实鉴权能力。

[IntentClassifier.classify](../src/adaptive_rag/agents/intent.py) 用完整匹配处理纯问候、明确转人工。其他问题交给模型，Pydantic 对标签、0～1 置信度、非空理由以及 intent_v1 版本做约束。异常或标签越界时回退规则，离线直接用规则。hybrid 模式的 overlay 优先处理超范围、人工接管、复合问候误判。trace.intent 保留 initial、final、initial_source、source、overlay_reason、failure。置信度尚未校准，规则分数也不代表正确概率。

| 标签 | 主要诉求 | 最终离线规则命中 / 样本 |
|---|---|---:|
| greeting | 纯问候 | 5/5 |
| chitchat | 闲聊与能力介绍 | 5/6 |
| faq_policy | 通用政策、发票、保修 | 14/16 |
| order_inquiry | 订单与支付状态 | 6/7 |
| logistics | 物流轨迹、催发货 | 7/7 |
| refund | 退款及到账 | 6/6 |
| return_exchange | 退货或换货 | 8/8 |
| cancel_order | 取消订单 | 6/6 |
| product_consult | 规格、材质和商品信息 | 7/7 |
| recommendation | 选购推荐 | 5/6 |
| coupon | 券和抵扣 | 6/6 |
| complaint | 投诉 | 6/6 |
| human_handoff | 人工接管 | 6/6 |
| out_of_scope | 超出客服范围 | 8/8 |

[AdaptiveRouter.route](../src/adaptive_rag/agents/router.py) 先区分实时操作、社交、超范围和明确的通用政策。其他输入由模型输出复杂度、置信度和理由，Python 的 STRATEGY_MAP 唯一决定策略。非法输出、异常或模型试图把非社交问题直接放行时，回退到独立条件与信息需求的计数。规则仍有歧义，带订单号的通用提问可能偏向业务分支。

| complexity → strategy | 实际问题 | 节点及边界 |
|---|---|---|
| simple → DIRECT | 你好 | guardrail → classify → route → direct，固定能力介绍 |
| single_hop → SINGLE | 私拆耳机还保修吗 | 进入 single，一轮检索，离线展示证据，在线生成时再核验 |
| multi_hop → MULTI | 满 59 元用包邮券寄新疆还收费吗 | 实测 multi → generate → verify → correct → verify，一轮证据充分 |
| tool_required → AGENT | 帮我取消 ORD10003 | agent 说明暂未接入，未查订单、未执行或转接 |
| out_of_scope → REFUSE | 帮我写论文 | route → refuse，原因为 out_of_scope。另有 guardrail → refuse 的安全短路 |

「取消订单的规则是什么」走 SINGLE，「帮我取消订单」走 AGENT。「你好，我想查一下订单」也走 AGENT。业务意图相近时，是否需要真实状态或产生操作决定了路由。

## 3. 为什么有时只检索一次

1. 从 [RAGPipeline.retrieve](../src/adaptive_rag/pipeline.py) 复用 Phase 2。默认 hybrid，BGE 和 BM25 各召回 8 个候选，用 RRF（k=60）取融合前 8，Cross-Encoder 精排后取 5 个。单轮默认用 chunk，可显式开启常规改写。多轮首轮始终查完整原问题。
2. [SelfRAGLoop.run](../src/adaptive_rag/retrieval/self_rag.py) 按首次命中的顺序，以 chunk_id 去重。每轮保留查询、排名、首次新命中和新增可见证据。跨轮分数不直接比较，累积后不再整体截断为 5 条。
3. [build_context](../src/adaptive_rag/retrieval/context.py) 先放命中子块，MULTI 默认再展开同篇短文，长文限制在同页同章节。按序列化 JSON 行和换行计算 4000 字符，放不下的整条跳过并记录 skipped_ids。候选数和实际证据数会不同。
4. [EvidenceGrader.grade](../src/adaptive_rag/retrieval/grading.py) 只判断**原问题能否由当前可见证据回答**。相关、充分、具体缺口、理由分别记录。充分但不相关或仍有缺口的矛盾输出会被拒绝。充分即停止，直接向生成器传同一个 Context。
5. 若不充分，[QueryRewriter.rewrite](../src/adaptive_rag/retrieval/query_rewrite.py) 读取原问题、missing_aspect、历史问题和约束，每轮取一条新的有效建议。地区、数字、金额单位、字母编码等需通过一致性过滤。用新问题执行本轮召回和精排，再以原问题评价累积证据。该过滤无法保证所有商品名和语义等价。
6. SINGLE 的 single_pass 表示未做充分性判定。MULTI 的 sufficient 表示通过。no_evidence、no_new_evidence、missing_aspect_empty、no_new_query、rewrite_error、max_hops 均保守停止。默认最多 3 轮，含首轮。grader_unavailable、retrieval_error 单列。混合检索可使用仍正常的一路，重排失败可沿用合并次序并记录异常。

这是提示词和结构化反馈驱动的工程实现，没有训练 Reflection Token。LangGraph 决定是否进入 multi，普通 Python 循环决定是否需要再查一次。

## 4. 回答为什么还要再检查

- [validate_answer](../src/adaptive_rag/generation/answer.py) 验证 Answer 结构和引用。非拒答必须引用实际证据，非法 JSON、越界 ID 或带引用的拒答不能通过。拒答不再消耗核验请求。
- [FaithfulnessChecker.check](../src/adaptive_rag/guardrails/faithfulness.py) 判断**回答中的具体结论是否有依据**。supported 与 complete 分开检查，金额、时效、地区、例外与引用对应关系都在检查范围内。只有明确支持且完整才发布。缺少完整性判断也不会放行。
- 仅当明确不支持且有剩余次数时，[correct_answer](../src/adaptive_rag/generation/correction.py) 接收原问题、原草稿、理由、错误短语与同一份证据，重新生成完整引用。重做结构、引用与忠实度检查。最多一次，失败则 validation_failed。支持但不完整、核验不可用、生成异常等各自有拒答原因。原始错误只用于内部纠错或受控样例。
- [Calls.at 与 usage](../src/adaptive_rag/providers/metrics.py) 用任务隔离的 ContextVar 接收 [OpenAIResponses](../src/adaptive_rag/providers/openai.py) 的用量，记录阶段、模型、成功或异常类型、耗时。请求成功与业务 JSON 通过是两个判断。缺失用量保留 null，另计 unknown_usage。

读 `--json` 时，先看 trace.nodes、intent、complexity、strategy，再按 rounds[].retrieval.runs 查看 Dense / BM25 / RRF，按 reranked 和 final 核对精排及入选结果。对比 new_hits、new_evidence、accumulated、evidence_count、evidence、skipped_ids 和 grade。最后核对 stop_reason、validations、checks、attempts、self_corrected、refusal_reason、calls、usage、ms.total。实验 JSON 为精简副本，保留各轮最终排名和实际证据 ID，完整原文和分支排名由运行时 trace 提供。

## 5. 评测与调整

### 5.1 意图识别和路由

上游 intent_100.jsonl 中使用 id、query、intent。规则全量跑 100 条。付费部分按文件顺序取每类第一条，共 14 条，同题比较。平均耗时按单次样本计，脚本每批至多并发两个样本。逐题、每类命中和混淆见[初测](phase3/intent-initial.json)及[规则调整后](phase3/intent-final.json)。

| 方案 | 命中 | 平均毫秒 | 请求 | 已报告 tokens |
|---|---:|---:|---:|---:|
| I-A 初始规则，全量 | 87/100 | 0.02 | 0 | — |
| I-A 调整后规则，全量 | 95/100 | 0.02 | 0 | — |
| I-A 初始规则，同一小样本 | 14/14 | 0.01 | 0 | — |
| I-B 模型，同一小样本 | 14/14 | 2053.39 | 14 | 3467 |
| I-C 快速规则 + 模型 + Overlay，同一小样本 | 14/14 | 1516.00 | 12 | 2981 |

调整了人工审核与退款、取消表达、签收政策与物流追踪等通用边界。规则剩余五个错误中，两个政策问题被判为退换货（如「7天无理由怎么算」），基础款推荐和闲聊被归入政策各一次，订单签收被判为物流一次。调参和复测共用数据，95% 仅为开发集结果。小样本中每类仅一例，三组相同的命中数不足以证明模型效果相同。

[路由初测](phase3/routes-initial.json)和[最终离线验收](phase3/routes-final.json)均为 20/20。最终 DIRECT 2、SINGLE 5、MULTI 5、AGENT 5、REFUSE 3，远程请求为零。逐题保存预期策略、实际策略、路径、原因和耗时。MULTI 离线进入 grader_unavailable 后拒答，策略命中并不表示成功生成答案。真实模型路由仅覆盖下方五题。

### 5.2 五题真实对照

[初测逐题结果](phase3/rag-initial.json)包括答案、引用、轮数、请求和耗时。使用相同的 39 篇政策、BAAI/bge-small-zh-v1.5、BAAI/bge-reranker-base、4000 字符和官方 gpt-6.2-sol，常规改写关闭。

- R-A 为 Phase 2 混合检索 + 精排 + chunk + 生成。计时从检索到获得校验后的回答，额外评分单列。
- R-B 使用同一次检索的相同排名，仅换成 parent 并做外部证据评分，不生成答案。用于区分父文档与补检的作用。
- R-C 重新执行完整自适应图。MULTI 使用 parent，SINGLE 使用 chunk。计时含决策、检索、生成或拒答和核验，不含共用预加载。初测索引和模型预加载约 7.98 秒。

| 案例 | A 与 B 的外部评分 | A 秒 / 生成 tokens | C 初轮 → 终止 | C 轮数 / 请求 / tokens | C 秒 |
|---|---|---:|---|---:|---:|
| r058 跨境退货与清关 | 充分 / 不足 | 3.50 / 758 | MULTI 不足 → 充分 | 3 / 9 / 11462 | 21.42 |
| 新疆、满 59 元、包邮券 | 不足 / 充分 | 3.01 / 703 | MULTI 充分，纠错后通过 | 1 / 7 / 8465 | 17.37 |
| 定制品过七天有质量问题 | 不足 / 充分 | 4.21 / 840 | MULTI 充分 | 1 / 5 / 4349 | 12.34 |
| SHIP0 每月领取上限 | 不足 / 不足 | 2.19 / 636 | SINGLE 未评分，生成时拒答 | 1 / 3 / 1119 | 6.13 |
| r034 洗涤与尺码 | 不足 / 不足 | 3.60 / 861 | MULTI 不足 → 无新增证据 | 2 / 4 / 2456 | 9.94 |

固定组五题用 5 次生成、3798 tokens，平均 3.30 秒。完整图用 28 次、27851 tokens，平均 13.44 秒，每题多约 10.14 秒。28 次中有 5 次意图、5 次路由、6 次评分、3 次反馈改写、4 次生成、3 次首检、1 次纠错、1 次复核。另有 10 次外部评分、9951 tokens，仅计入实验账本。时延为单次实测，受生成长度、服务端和网络波动影响。

#### 逐题回答质量复核

以下是按[初测原始回答、引用和拒答字段](phase3/rag-initial.json)与完整演示政策进行的人工对照。R-A 是 Phase 2 的混合检索加精排配置，R-C 是 Phase 3 自适应图。R-B 未生成答案，不纳入回答质量比较。正确性看已说出的事实与适用范围，完整性看用户问到的各项是否有明确答复，拒答另按 `answer.refused` 和是否有充分理由判断。表中的两题[复测](phase3/rag-retest.json)仅在下节单独讨论。

| 问题 | Phase 2 的正确性与完整性 | Phase 3 的正确性与完整性 | 拒答与质量判断 |
|---|---|---|---|
| r058 跨境购 | 正确回答不支持七天无理由，明确保税仓清关通常 3～7 天。两问均覆盖 | 同样限定渠道、时效和质量问题申请条件，引用相同的两条政策 | 均未拒答。答案质量相当，额外补检未带来关键事实 |
| 新疆运费 | 门槛、券和附加费金额正确，但把当前片段未列新疆说成政策未列明，未明确回答寄新疆是否收取 | 正确关联地区与收费条款，明确满 59 元仍加收 8 元，包邮券不可抵扣 | 均未拒答。Phase 3 补齐决定性条件，修正了对政策覆盖范围的表述 |
| 定制品过七天 | 正确区分无理由与质量问题，提到数码和跨境时限，但未说明一般商品举证期限，数码视频要求不能代替通用规则 | 正确说明仍可申请、通常须签收后 15 日内提交凭证，注明特殊类别和审核条件 | 均未拒答。Phase 3 的通用时限更完整，两者都没有承诺退款成功 |
| SHIP0 月领上限 | 明确指出缺失的是每账号每月领取张数，未猜测数字，给出核实渠道 | 没有编造上限，但只提示证据不足，未指明缺失项 | 均合理拒答。Phase 2 的解释更具体。两者都不因缺少政策未给出的数字而扣完整性分 |
| r034 洗涤与尺码 | 说明洗后不适用无理由、质量问题可换货、尺码表误差边界及测量限制，对洗后退款保留判断。主要问题已有答复，未单列与吊牌不符的质量认定条件 | 两轮后统一拒答，没有给出错误事实，也未传达已有依据的两项结论 | Phase 2 未拒答，Phase 3 过度拒答。应保留对退款结果的不确定性，已知规则仍可告知 |

五题中，Phase 2 拒答 1 次，Phase 3 拒答 2 次。共同的合理拒答是 SHIP0，新增的过度拒答是 r034。Phase 3 在新疆和定制品两题补齐了关键条件。当前对照同时改变了上下文模式、决策和核验流程，不能把这两题的增益单独归给反馈检索。

### 5.3 核对政策、反馈路径与复测

**跨境购**　[原文](../knowledge/cross_border.md)分别说明不适用七天无理由和保税仓通常 3～7 天清关。两个子块首轮已排第 1 和第 4。初测 R-C 仍要求非保税仓时效，依次补查非保税仓、海外直邮，新增了物流等片段，未给出相应直邮条款。最终答复限定了保税仓范围。A 与 B 对同一关键证据的判定不一致，反映评分波动。不能归功于补检。

调整 [GRADE](../src/adaptive_rag/retrieval/grading.py)，要求按原话拆分需求，允许明确范围内的回答，禁止强加未询问的渠道。复测改为首轮充分，纠错后通过，3 → 1 轮、9 → 7 次、11462 → 7222 tokens，21.42 → 23.75 秒。调用减少未带来本次延迟下降。

**新疆费用**　对照[配送说明](../knowledge/shipping.md)，A 只给出条件答复，B 和 C 展开的 shipping_6c5f3232_00 明确新疆属于偏远地区，_01 说明满 59 元免基础运费、附加费 8 元不可用包邮券抵扣。C 第一轮即充分，生成后经纠错复核通过。这个收益来自 parent。

单独[受控移除地区条款](phase3/checks.json)后，模型指出缺少新疆的适用性，第一次改写没有合法建议。原始失败候选未保存，无法断定是哪项过滤导致。随后在提示中显式提供原问题的数字和地区约束，禁止照搬缺口描述里的额外数字。[受控复测](phase3/feedback-retest.json)得到合法的新问题，保留 59 元和新疆，没有添加 8 元。真实 chunk 补检新增 3 条，但仍未命中地区清单，二次评分正确保持不足。此处手工固定首轮两条证据，仅回放改写、检索和评分，未运行整图。确定性测试另验证了首轮只有售后、第二轮补齐清关并联合生成的成功路径。

**定制品**　[退换货政策](../knowledge/return_policy.md)明确区分定制品不适用无理由和质量问题仍可退。parent 补上一般质量问题须在签收后 15 日内提交凭证，C 给出有条件答复。数码、跨境等特殊类别时限不应泛化。回答有提及额外类别，仍可缩短。

**SHIP0**　[券规则](../knowledge/coupons.md)没有给出所问每月领取张数。C 未编造上限，拒答合理。固定流程的答复更明确指出缺失项，图中的统一拒答损失了一些解释性。

**服饰 r034 的拒答归因**　原问为「衣服洗了还能退吗，尺码差多少算质量问题？」。按两个并列问题理解，整题拒答的主要原因是 EvidenceGrader 扩大了必答范围，又触发了整题保守拒答。用户可能在问同一件衣服，但未明确要求在质量审核通过的前提下判定能否退款。

| 待判断的事项 | 原文支持到哪里 |
|---|---|
| 洗过是否还能退 | [服饰细则](../knowledge/return_apparel.md)明确洗后不适用无理由退货。不能扩大为洗后任何情况都不能退 |
| 尺码差多少算质量问题 | 同一细则将与吊牌不符超过 1.5 cm 列为质量问题，可换货。[换货与尺码](../knowledge/exchange_size.md)对照尺码表规定绝对误差不超过 1.5 cm 合格，超过可免费换货。[尺码指南](../knowledge/size_guide.md)要求按图示测量 |
| 洗后确有质量问题能否退货退款 | [通用政策](../knowledge/return_policy.md)有质量举证和审核退款条款，服饰细则明确了换货，但没有写明洗后退款的适用边界。若用户明确追问这一组合条件，需要保留判断或人工确认 |

上游 `eval/dataset/rag_eval.jsonl` 中 r034 标注了 return_apparel 与 exchange_size，关键词仅为「洗涤」，只能辅助核对检索，不能代替对用户意图的判断。初测和复测的 `cases.r034.R-C.rounds[0]` 均有 17 条可见证据，包含上述服饰、换货与测量条款，预算未跳过片段。两次评分理由均能复述已知条件，但将洗后质量退款列为必要缺口。第二轮新增可见证据均为 0，系统以 `no_new_evidence` 停止，`reason=insufficient`，没有生成或核验草稿。复测仍为 2 轮、4 次、2636 tokens、10.21 秒。

因此，缺少的是更窄情形的明确退款依据。原题可以给出有边界的答复。该例归入证据充分性判断与整题拒答策略的局限，不能计为答案幻觉或尺码条款漏检。Phase 3 保留现有行为。

两题的[复测记录](phase3/rag-retest.json)只涉及 R-C，未覆盖全部问题，也未将两次结果混算。随后收紧改写约束和完整性门槛，完成离线回归，未再次付费重跑五题。

### 5.4 忠实度、完整性和纠错

[受控检查](phase3/checks.json)使用真实政策片段与预先设定的回答。7 个非拒答案例的支持判定与预期一致，另 1 个拒答跳过。人工对照了配送、券、清关、服饰和退换货条款。

| 输入情况 | 模型判定或动作 |
|---|---|
| 正确 8 元 | 有依据、完整 |
| 误写 15 元 | 不支持，纠正为 8 元，补充包邮条件，仍引用 shipping_6c5f3232_01，结构、引用和复核均通过 |
| 清关通常 1 天、新疆不属偏远 | 两个独立用例均不支持 |
| 满 59 元完全免费、引用真实券条款却声称可以抵扣 | 两个独立用例均不支持 |
| 问基础与偏远两项，只回答基础运费 | 支持但不完整 |
| SHIP0 拒答 | 不调用核验器 |

初次答案与评价使用相同模型，判断可能相关。小样本未估计生产幻觉率或独立准确率。

#### 两个评价维度如何单独统计

[FaithfulnessResult](../src/adaptive_rag/guardrails/faithfulness.py) 用 `supported` 表示事实是否有依据，用 `complete` 表示是否覆盖问题。两项来自同一次评价，可分开统计，不能视为两位独立评审。[AdaptiveRAG.check](../src/adaptive_rag/agents/graph.py) 将每次结果写入 `trace.checks[]` 的 `status`、`complete` 和 `span_count`。顶层 `trace.faithfulness` 仅是最后一次的支持状态，不能单独用它推断完整性。

| 受控记录 | supported | complete | 分析口径 |
|---|---|---|---|
| supported 正确金额 | true | true | 事实有依据且回答完整 |
| partial 仅回答基础运费 | true | false | 遗漏附加费，归入不完整。图会以 incomplete 拒答，不进入纠错 |
| amount、time、region、exception、citation | false | true | 涵盖所问事项但结论失实或没有依据。遗漏例外若导致错误断言，错误断言本身应计为不支持 |
| abstain 主动拒答 | 未评 | 未评 | 单独审查拒答合理性 |

按 [checks.json](phase3/checks.json) 的首次判断，7 条已评草稿中有依据 2 条、完整 6 条，两者同时满足 1 条。金额纠正后的复核为两项均真，单列为修复结果。刻意构造的错误样例不能用于估算线上错误率。真实新疆题的 checks 也从 `unsupported / true` 变为 `supported / true`，修正的是事实支持性。

统计时区分首次草稿与最后一次核验。空 checks、unavailable 和缺失的 complete 都不能当成否定判断。当前图对 `supported=true` 且 `complete=null` 也会保守地以 incomplete 拒答，因此须读取原字段区分未知与明确不完整。R-A 未执行同样的忠实度核验，五题跨版本比较使用上面的原文复核。

### 5.5 账本与测试

| 付费实验 | 请求 | tokens |
|---|---:|---:|
| I-B、I-C | 26 | 6448 |
| 五题 A/B/C，含外部评分 | 43 | 41600 |
| 受控核验、纠错及缺口 | 11 | 3937 |
| 两题复测 | 11 | 9858 |
| 受控反馈复测 | 2 | 1157 |
| 合计 | 93 | 63000 |

按各文件 calls 项汇总，与本地共享请求账本一致。上限 96，成功响应 93，传输失败 0，未知用量 0。模型给出的不可用建议、业务拒答仍消耗请求。未做全量付费意图或 65 题重跑。

Python 3.12.16、LangGraph 1.0.10，pip check、Ruff check、Ruff format --check（111 个文件）通过。原有 108 项保留，[新增测试](../tests/test_adaptive.py) 59 项，全量 167 项通过（3.43 秒）。测试使用替身，覆盖护栏、标签与策略、异常降级、预算、跨轮去重、终止条件、引用与纠错、并发隔离和调用统计。另经 CLI 实跑五条离线路径，SINGLE 得到 5 条证据，MULTI 展开至 11 条，实际确认 Dense、BM25、RRF 和本地精排均有结果，零远程调用。

测试中曾发现自定义检索器以 hybrid 为计时键时触发 KeyError，已允许累加新增阶段。图入口也已限制只接收问题，拒绝继承旧请求的运行字段。离线仍可显示固定问候、业务占位和拒答提示，显式 retrieve-only 时屏蔽回答。

**最后一次优化后的复核**　原执行顺序为修改图输入隔离、离线行为、反馈约束及完整性门槛，格式化后再执行上述 167 项测试。收尾时于 2026-12-19 21:42:07（UTC+8）再次运行全量离线 pytest，167 项全部通过，耗时 4.47 秒。pip check 和两项 Ruff 检查均通过。复跑前后对 src、tests、examples 下全部 Python 文件及 pyproject.toml 共 64 个文件按相对路径和内容计算的 SHA-256 汇总值一致，均为 `ba46e19f16c9941d2e85284e0ca9802930fcb0663d5e318a4a269a4f2bfcd3c2`。此次只补充文档与复核，未改业务代码、测试或原始实验数据，未新增付费请求。

## 6. 与上游的差异及文件入口

[参考版本与许可](../NOTICE.md)沿用上游 2a12a62。可对照其 `app/agents/graph.py`、`app/agents/nodes/`、`app/retrieval/adaptive.py`、`app/retrieval/self_rag.py`、`app/guardrails/hallucination.py` 和 `app/prompts/` 阅读。

| 环节 | 本仓库的取舍 |
|---|---|
| 图与模型 | 高层图保留 Node/Edge，节点方法集中在 agents/graph.py，提示与对应模块放在一起。继续使用已有 Provider 和官方 Responses 接口，简化依赖注入 |
| 决策 | 沿用标签与策略语义，模型只输出复杂度，由代码唯一映射，避免字段冲突 |
| 评价 | 先做预算限制与父文档扩展，再用实际证据评分。评分异常时保守退出，避免将非空候选直接视为充分 |
| 反馈 | 复用 Phase 2 的检索和改写。记录每轮命中及实际可见证据，明确区分缺口、重复查询与无新增证据 |
| 核验 | 在引用合法性之外分开检查忠实度和完整性。最多改一次并复核，不做上游额外节选回退和多次重判 |
| 范围 | 不接工具、持久化、外部向量库或服务端。AGENT 只说明能力边界 |

新增模块和现有模块调整见上文源码链接。依赖由 [pyproject.toml](../pyproject.toml) 管理，[Settings.adaptive](../src/adaptive_rag/config.py) 复用固定链路参数。评测脚本为 [examples/evaluate_adaptive.py](../examples/evaluate_adaptive.py)。仓库外的参考数据与本地模型目录只用于复现实验。

## 7. 本地复现

在自建仓库根目录使用 PowerShell。新机器先用 `conda env create -f environment.yml` 创建环境。需要提前缓存 BGE 和重排器，或将下方 `$ranker` 换成本地权重目录。测试无需云端密钥。

```powershell
conda activate adaptive-rag-dev
python -m pip install -e ".[dev,bge]"
python -m pip check
python -m pytest -q -p no:cacheprovider --basetemp (Join-Path $env:TEMP ("rag-test-"+[guid]::NewGuid()))
python -m ruff check . --no-cache
python -m ruff format --check . --no-cache

$ranker = "../phase0/models/bge-reranker-base"
$dataset = "../reference/Adaptive-rag/eval/dataset/intent_100.jsonl"
python -m adaptive_rag --adaptive --offline --trace "你好"
python -m adaptive_rag --adaptive --offline --retrieve-only --reranker-model $ranker --json "跨境购能七天无理由吗？清关多久？"
python examples/evaluate_adaptive.py --part intent --dataset $dataset --output .cache/intent-review.json
python examples/evaluate_adaptive.py --part routes --reranker-model $ranker --output .cache/routes-review.json
```

| 参数 | 行为 |
|---|---|
| 不传 --adaptive | 默认固定 Dense，保留 Phase 2 CLI |
| --adaptive | 默认 hybrid、精排开启、普通改写关闭。可用 --retriever、--no-rerank、--rewrite 覆盖，普通改写仅用于 SINGLE |
| --recall-k 8、--top-k 5、--max-context-chars 4000 | 各路与融合深度、每轮最终候选、可见证据预算 |
| --context、--multi-context | 省略时单轮 chunk、多轮 parent。显式 --context 同时影响两者，--multi-context 可单独覆盖 |
| --max-retrieval-hops 3、--max-correction-attempts 1 | 检索至少一轮，纠错可为 0 或 1。未提供跳过在线必需核验的开关 |
| --offline、--retrieve-only | CLI 两者均不构造云端模型，前者还限制模型下载。后者不产生正式回答。Python 接口显式注入在线模型并仅检索时仍可做分类、路由与证据评价 |
| --trace、--json | 查看节点及证据，或导出结构化结果 |

在线问答需配置 OPENAI_API_KEY，也可用 --env-file 指定本机文件。无密钥时自适应入口可给出本地固定提示，不能完成在线生成或评分。以下命令会产生费用，仅在明确授权后选用，使用公开演示问题。普通问答 CLI 不计入实验脚本的限额。

```powershell
python -m adaptive_rag --adaptive --trace --reranker-model $ranker "私拆耳机还保修吗"
python examples/evaluate_adaptive.py --part intent --dataset $dataset --live --output .cache/intent-live.json
python examples/evaluate_adaptive.py --part rag --live --reranker-model $ranker --output .cache/rag-live.json
python examples/evaluate_adaptive.py --part checks --live --output .cache/checks-live.json
python examples/evaluate_adaptive.py --part retest --only r058 r034 --live --reranker-model $ranker --output .cache/retest-live.json
python examples/evaluate_adaptive.py --part feedback --live --reranker-model $ranker --output .cache/feedback-live.json
```

评测脚本拒绝覆盖已有输出。运行前核对本地 `.cache/phase3-requests.log` 和授权预算，--max-calls 是同一账本的累计尝试上限，默认 96，本次已使用 93。脚本应单进程运行，不要并行启动多个实验。若达到上限会中止，已有分批写入不代表整组完成。intent 的付费分组固定为每类一条。重跑使用当前代码，不能保证逐字重现旧提示、实时模型输出或耗时。

## 8. 后续判断

反馈检索的独立收益、部分回答、轻量路由和评价模型的验证方案已列入[Phase 6 优化计划](roadmap.md#phase-6-优化计划)。当前数据不足以决定生产阈值。未启动 Phase 4。
