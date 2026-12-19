# Phase 2 混合检索与检索优化 · 开发和验收报告

## 1. 交付结论

在 Phase 1 的 `96e02f0` 基线上增加可组合的检索流程，保留原知识库、分块、默认 Dense、父文档扩展、生成和引用校验。Phase 1 的[实验记录](phase1.md)与[三次生成记录](phase1-live.json)保留原样。

**实测建议**。继续用 Dense 作为兼容默认。需要更好的前几名排序时优先试 `--retriever hybrid`。在本机 CPU 上，RRF 将首位命中从 53 提至 56，开启真实精排后为 58，但后者每题平均增加约 494 ms。三者均已找齐 65 题的 Top-5 标注文档。不能据此推断答案正确率、真实用户满意度或生产吞吐量。E 组真实改写已完成 65 题对照，64 题采用改写，1 题回退。文档指标与 D 持平，详见第 4.5 节。

## 2. 结构与文件职责

```mermaid
flowchart TD
  Q["原问题"] --> W{"启用改写且模型可用"}
  W -->|是| X["原问题加有效改写，默认最多两条"]
  W -->|否或失败| Y["仅原问题"]
  X --> R{"逐条检索"}
  Y --> R
  R -->|dense| A["BGE 向量排序"]
  R -->|bm25| B["jieba 与 BM25Okapi"]
  R -->|hybrid| H["向量与 BM25 各取 8 条"]
  H --> F["每条查询独立 RRF，保留 8 条"]
  A --> M["按查询和名次去重"]
  B --> M
  F --> M
  M --> P{"精排已启用且有候选"}
  P -->|是| C["原问题与每个候选配对，Cross-Encoder 批量打分"]
  P -->|否| T["取最终前 5 条"]
  C --> T
  T --> E["原有 build_context 和可选 parent"]
  E --> G["仅返回证据或生成并校验回答"]
```

以下短路径相对 `src/adaptive_rag/`。每次 `ask` 的追踪记录独立，阻塞检索与精排使用 `asyncio.to_thread`。没有引入图、反馈循环、工具或外部存储。

| 文件 | 入口和职责 |
|---|---|
| [config.py](../src/adaptive_rag/config.py)、[cli.py](../src/adaptive_rag/cli.py) | `Settings` 扩展原四个参数，新增检索器、深度、改写和精排设置。`_args`、`_run` 和 `_display` 负责选择与展示。 |
| [retrieval/base.py](../src/adaptive_rag/retrieval/base.py)、[vector.py](../src/adaptive_rag/retrieval/vector.py)、[__init__.py](../src/adaptive_rag/retrieval/__init__.py) | 同步 `Retriever.search(query, top_k)`、`Hit(chunk,score,rank,source)`、`index_text`。旧 `retrieval.vector.Hit` 可继续导入，前三个位置参数不变。 |
| [tokenizer.py](../src/adaptive_rag/retrieval/tokenizer.py)、[bm25.py](../src/adaptive_rag/retrieval/bm25.py) | `tokenize`、`BM25Index`，统一索引和查询分词，过滤无交集的片段。 |
| [fusion.py](../src/adaptive_rag/retrieval/fusion.py)、[hybrid.py](../src/adaptive_rag/retrieval/hybrid.py) | `reciprocal_rank_fusion`、`merge_queries`、`HybridRetriever.recall/search`、`Recall`。保留各路结果、耗时与降级信息。 |
| [query_rewrite.py](../src/adaptive_rag/retrieval/query_rewrite.py) | `QueryRewriter.rewrite` 复用 `LanguageModel.generate`，`Suggestions` 验证 JSON，`Rewrite` 返回实际问题和回退原因。 |
| [providers/reranker.py](../src/adaptive_rag/providers/reranker.py)、[retrieval/reranker.py](../src/adaptive_rag/retrieval/reranker.py) | `PairScorer` 独立于 `Embedder`。`CrossEncoderScorer` 负责懒加载、推理，`rerank` 负责配对、校验、排序。 |
| [pipeline.py](../src/adaptive_rag/pipeline.py)、[embeddings.py](../src/adaptive_rag/providers/embeddings.py)、[openai.py](../src/adaptive_rag/providers/openai.py) | `build_index` 装配检索器。`RAGPipeline.ask` 支持独立注入 `retriever/rewrite_model/scorer`。两个已有 Provider 补模型名供 `Result.trace` 记录。 |
| [pyproject.toml](../pyproject.toml)、[评测脚本](../examples/evaluate_retrieval.py)、[评测摘要](phase2-results.json) | 新增两项分词与关键词检索依赖。统一跑 A～D，E 需显式指定。摘要含口径、耗时、相对 A 的逐题倒数排名变化和四个案例。 |
| [检索测试](../tests/test_retrieval.py)、[改写与精排测试](../tests/test_refinement.py)、[评测测试](../tests/test_evaluation.py) | 分别验证基础检索、端到端组合与降级、指标和 E 组调用边界。 |

## 3. 技术原理与边界

### 3.1 中文分词与 BM25

对文档和问题都做 NFKC 归一化、小写转换。先识别英文、数字、型号与券码，保留内部点、短横线、下划线，如 `xz-11`、`new10`、`3.5`。连续汉字交给 jieba。空白和独立标点不入索引，保留普通中文词，未另设停用词。`body/section/full` 分别选正文、最近章节加正文、再加文档标题。三类模型共享文本模式，引用正文不受影响。

使用 `jieba 0.42.1` 与 `rank-bm25 0.2.2`。对分词后非空的子块建立 `BM25Okapi`。令 N 为入索引块数，n 为包含词 t 的块数，f 为该词在块 d 中的出现次数，L 为块词数，avgL 为平均块词数。库对查询词逐项求和。

```text
idf_raw(t) = ln((N - n + 0.5) / (n + 0.5))
score(d,q) = Σ idf(t) × f × (k1 + 1) / [f + k1 × (1 - b + b × L / avgL)]
```

默认 `k1=1.5` 控制词频饱和，`b=0.75` 控制长度归一化。库用 `epsilon × 平均原始 IDF` 替换负 IDF，默认 epsilon 为 0.25。极小语料的均值仍可能为负，恰好一半文件包含某词时该词 IDF 为零。因此检查 `doc_freqs` 和查询词项是否有交集，不以分数正负判断。按得分稳定降序，同分保持原库顺序。空语料、空白查询、非正 K 显式报错。纯标点、无匹配或全库无有效词项返回空列表。Dense 不做关键词交集过滤。

### 3.2 Dense、RRF 与跨查询合并

Bi-Encoder 将文档和问题分别编码，文档矩阵可以复用。沿用 `BAAI/bge-small-zh-v1.5` 的 512 维归一化点积。BM25 侧重词项匹配，向量侧重语义相似。两者的数值尺度不同，只使用名次融合。

```text
RRF(d) = Σ 1 / (rrf_k + rank_i(d))
```

每路独立取 `recall_k=8`，名次从 1 起。同一路重复 ID 只投一次，缺席贡献为零。两路合并用 `chunk_id`，`rrf_k=60`，降序稳定排序，同分按首次出现决定，先 Dense 后 BM25。每条问题只保留 8 个融合候选。例如 r023 的新客券与秒杀分别以 (1,2) 和 (2,1) 命中，都得到 `1/61+1/62≈0.0325225`，新客券在 Dense 更靠前，因而排第一。

单路建库或查询异常会记录阶段和异常类型，另一条正常时继续融合，只有一路的 RRF 分数仍是名次贡献。两路异常抛出 `RuntimeError`。正常空结果与检索故障分开记录。纯 Dense 与纯 BM25 使用 `max(top_k, recall_k)`，保留 Phase 1 单路请求超过 8 条的能力。混合检索严格按每路 `recall_k` 截断，`top_k` 只限定最终上限。

### 3.3 改写与去重

输入仅为原始问题及改写系统指令。要求保留语义、名称、金额、时间和地区，不增事实、不回答。期望返回例如 `{"queries":["新疆订单实付59元使用包邮券是否免偏远附加费"]}`。用户问题必须排第一。严格校验字段和类型，最多接受三条建议，去空白、忽略大小写和空白差异去重。对英文数字组合、常见数值单位和省级地名做显式约束检查。无法穷尽商品名、县市、中文数字与否定语义，第 4.5 节记录了复合问题的实际漏项。

默认只执行原问题和第一条可用改写，`max_queries` 为 1 时直接跳过模型。模型不可用、调用异常、结构错误或筛选后无有效建议时，保留原问题并记录原因。CLI `--offline` 和 `--retrieve-only` 均不调用远程改写或生成。在线普通问答开启改写可能产生两次模型请求。E 组通过独立的 `rewrite_model` 仅调用改写，不向模型发送政策或请求生成。

不同问题各自召回与融合。按问题执行顺序和各自排名取首次出现的子块，`origins` 记录一基查询编号。两条查询最多 16 块。**关闭精排时，如果原问题已返回至少 5 块，新增的改写候选不会进入最终 Top-5**。未做第二次跨问题分数融合。

### 3.4 精排与上下文

Cross-Encoder 将原问题和每条候选文本一起编码，允许两端词元交互，计算量随候选数量增加。用 `sentence-transformers 3.4.1` 的 `CrossEncoder.predict` 批量打分，按行索引映射回原块。要求一维、数量匹配、数值有限。稳定降序后再截断。分数用于本次排序，不当作回答正确概率。

无候选时管线不加载精排模型。首次使用按需加载，后续复用。离线模式仅允许本地目录或缓存。加载失败、推理异常和非法分数会保留合并顺序，`reranked=null`，异常类型进入 `failures`。不会用字面重叠模拟精排。基准脚本主动预载，分离加载与推理耗时，模型不可用时不能形成合格的 D 组成绩。

最后由 `build_context` 决定证据。原有 `chunk/parent`、4000 字符预算、空证据不发生成请求、引用范围与拒答校验不变。`source` 表示得分来源，政策文件名取 `hit.chunk.source`。

### 3.5 与上游实现的差异

对照本机固定版本 [上游检索模块](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval) 和 [retrieval_node](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/agents/nodes/retrieval.py)。

| 上游 | 本项目及原因 |
|---|---|
| BM25 用正文，jieba 处理整串，直接排序前 K | 三路统一文本模式，先保护券码及型号，过滤零交集。早期上游 BM25 实验和当前 B 组口径不同。 |
| 先 BM25 后向量，融合后截断，两路均无结果时报错 | Dense 优先作为平分顺序，单路隔离，区分无命中与故障，保留各阶段追踪。 |
| 图节点按复杂度设定深度，使用检索缓存 | 同步检索协议配合异步管线，固定可调深度，便于验证各模块的独立贡献。 |
| 改写合并与正文精排在检索节点组合 | 保留首次命中顺序和原问题精排，独立开关、限制条件检查和来源追踪。精排失败保持原序，防止把替代算法计作模型效果。 |

## 4. 可复现实验

### 4.1 安装与运行

在自建仓库根目录执行。已存在 `adaptive-rag-dev` 时跳过创建。使用 Python 3.12、CPU、torch 2.9.1、transformers 4.56.2。默认 Dense 及精排需要 `bge` 依赖组。仅 BM25 可用基础安装。原有 `docs` 可选依赖不变。

```powershell
conda env create -f environment.yml
conda activate adaptive-rag-dev
python -m pip install -e ".[dev,bge]"
$env:OMP_NUM_THREADS = "3"
python -m adaptive_rag --offline --retriever bm25 --trace "NEW10满多少能用"
python -m adaptive_rag --offline --retriever hybrid --recall-k 8 --top-k 5 --json "私拆耳机还保修吗"
```

本机已有 `BAAI/bge-small-zh-v1.5` 缓存和 Phase 0 存放的 `BAAI/bge-reranker-base` 本地权重。以下两个变量只是本机复跑示例。其他工作区把评测文件路径换为下载位置，把精排模型设为缓存的模型名或本地权重目录。没有模型时可先用 `--retrieve-only --retriever hybrid --rerank` 联网准备开源模型，该模式不请求 OpenAI。实际以追踪中的模型和降级字段确认是否加载成功。

```powershell
$dataset = "../reference/Adaptive-rag/eval/dataset/rag_eval.jsonl"
$ranker = "../phase0/models/bge-reranker-base"
python -m adaptive_rag --offline --retriever hybrid --rerank --reranker-model $ranker --trace "如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？"
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
New-Item -ItemType Directory -Force .cache | Out-Null
python examples/evaluate_retrieval.py $dataset --reranker-model $ranker --output .cache/summary.json --details .cache/details.json
python examples/evaluate_retrieval.py $dataset --groups A B C
```

**下方命令会产生费用**。本次已获授权执行第二行对应的 E 组，未执行第一行的在线问答。复跑前应确认预算，在进程环境提供官方 API 凭据，并更换输出路径以保留原记录。第一行是一道完整在线问答。第二行仅运行 E 组，针对 65 条公开评测问题每题尝试一次真实改写，使用 `gpt-6.2-sol`，不会生成答案。不要把此选项加入默认验收脚本。

```powershell
python -m adaptive_rag --retriever hybrid --rewrite --rerank --reranker-model $ranker --trace "私拆耳机还保修吗"
python examples/evaluate_retrieval.py $dataset --live-rewrite --reranker-model $ranker --output .cache/e.json --details .cache/e-details.json
```

| 参数 | 默认值与说明 |
|---|---|
| `--retriever`、`--text-mode` | `dense`、`section`。可改 `bm25/hybrid` 和 `body/full`。 |
| `--recall-k`、`--top-k`、`--rrf-k` | 8、5、60。分别控制每路与融合深度、最终上限、名次平滑。 |
| `--bm25-k1`、`--bm25-b` | 1.5 和 0.75，要求 k1 为有限正数，b 在 [0,1]。 |
| `--rewrite / --no-rewrite`、`--max-queries` | 关闭、2。含原问题，最多 4。 |
| `--rerank / --no-rerank`、`--reranker-model` | 关闭、`BAAI/bge-reranker-base`，可指定路径。 |
| `--reranker-device`、`--reranker-batch-size`、`--reranker-max-length` | `cpu`、8、512。 |
| `--context`、`--max-context-chars` | `chunk`、4000。可按预算展开 `parent`。 |

`--trace` 展示运行轨迹与最终证据，`--json` 输出结构化对象。查看 `trace.original/queries` 和 `runs[]` 的 `dense/bm25/rrf` 明细，未执行的阶段省略。`merged` 与 `origins` 说明合并前后出处，`reranked` 保留完整精排名次，`final` 是最终命中，`evidence_ids` 对应顶层 `evidence`，`citations` 才是生成引用。`models/reranker/failures/ms` 记录模型、异常类别与耗时，毫秒值包含检索总时间与各子阶段，不能相互重复求和。

### 4.2 测试与真实推理

- 原有 59 项先独立通过。新增 49 项。全量 **108 passed，1.98 秒**。`pip check` 无依赖冲突，Ruff 检查通过，格式检查 96 个文件符合规范。当前执行账号无法访问旧 pytest 临时目录，实际用 `python -s -m pytest -p no:cacheprovider --basetemp (Join-Path $env:TEMP ("rag-test-"+[guid]::NewGuid())) -q`，Ruff 加 `--no-cache`。没有跳过测试。
- 单元测试覆盖非正 BM25 分数、空结果、RRF 同分与双路故障、改写结构及限制、来源去重、原问题配对、非法评分、精排空输入、离线禁用、父文档和引用、MRR 与 E 组调用隔离。E 组单元测试使用替身，真实接口验收见第 4.5 节。
- Windows CPU，`OMP_NUM_THREADS=3`。A～D 各 65 题，另加新疆探针，不计入指标。首轮 BGE 初始化 **5038.91 ms**，包括首次导入。Cross-Encoder 预载 **850.08 ms**，本地权重文件约 1.11 GB。A/B/C/D 建索引分别用 572.03、602.30、1111.15、725.20 ms。首次 jieba 词典准备包含在 B 的建库耗时。D 的 65 题都实际调用精排，无模型降级。第二轮重新加载分别为 5763.16、678.65 ms，四组最终排名和逐题指标全部复现。

### 4.3 结果与统计口径

使用上游固定提交 [rag_eval.jsonl](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/eval/dataset/rag_eval.jsonl)，60 道单文档、5 道双文档。39 篇政策、127 个子块，统一 `section` 模式。评测按子块名次取前五，用 `Path(chunk.source).stem` 映射文档标签。同一文档的不同块占不同名次。Top-1 看首块所属文档，Any 看是否至少命中一篇，All 看是否覆盖全部标注。MRR@5 取第一篇相关文档所在子块名次的倒数，前五未命中计零，再按 65 题平均。候选覆盖在合并去重后、最终截断之前计算。

| 组 | 首位命中 | Any@5 | All@5 | MRR@5 | 平均候选 → 最终块数 | 候选覆盖全部标注 | 平均检索 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A Dense | 53/65 (81.54%) | 65/65 | 65/65 | 0.8890 | 8 → 5 | 65/65 | 5.91 |
| B BM25 | 51/65 (78.46%) | 64/65 | 63/65 | 0.8774 | 7.22 → 4.77 | 65/65 | 0.45 |
| C Hybrid + RRF | 56/65 (86.15%) | 65/65 | 65/65 | 0.9236 | 8 → 5 | 65/65 | 10.96 |
| D C + Cross-Encoder | 58/65 (89.23%) | 65/65 | 65/65 | 0.9462 | 8 → 5 | 65/65 | 504.51 |
| E D + LLM 改写 | 58/65 (89.23%) | 65/65 | 65/65 | 0.9462 | 10.63 → 5 | 65/65 | 2580.47 |

| 组 | Dense ms | BM25 ms | RRF ms | 合并 ms | 精排 ms |
|---|---:|---:|---:|---:|---:|
| A | 5.619 | — | — | 0.026 | — |
| B | — | 0.257 | — | 0.021 | — |
| C | 9.995 | 0.491 | 0.046 | 0.043 | — |
| D | 7.173 | 0.343 | 0.030 | 0.028 | 496.618 |
| E | 15.966 | 0.690 | 0.067 | 0.032 | 521.575 |

E 另有 2041.486 ms 平均改写耗时，已计入上表检索总耗时。

首轮详见 [phase2-results.json](phase2-results.json)。检索总耗时含异步调度、轨迹收集及最终截断，不含建库、预载、上下文构建或生成。各组顺序执行，CPU 状态会波动。第二轮 D 平均 378.43 ms，其中精排 371.52 ms。未做并发压测，两次结果不作为服务承诺。

### 4.4 从具体证据解释变化

下表每格为“名次 / 本阶段得分”，不同列分值不可相互比较。内容为清洗后的政策节选。`phase2-results.json` 中 `cases` 储存四个探针的前后子块 ID 和分数，行序即名次。完整 65 题的各路轨迹可用 `--details` 生成。

| 问题与目标证据 | A | B | C | D |
|---|---:|---:|---:|---:|
| r009 客服工作时间到几点 · [客服时间](../knowledge/faq.md)“在线客服 9:00-24:00” | 2 / 0.63017 | 1 / 6.99653 | 1 / 0.03252 | 1 / 0.97101 |
| r023 NEW10 满多少能用 · [新客券](../knowledge/coupons.md)“满 99 减 10” | 1 / 0.70538 | 2 / 5.60481 | 1 / 0.03252 | 1 / 0.99651 |
| r031 私拆耳机还保修吗 · [保修范围](../knowledge/warranty.md)“进液、摔损、私拆、非授权改装不在保” | 5 / 0.56407 | 1 / 9.66610 | 1 / 0.03178 | 1 / 0.92340 |
| r034 衣服洗了还能退吗尺码差多少算质量问题 · [尺码误差](../knowledge/exchange_size.md)“超过 1.5cm 可免费换货” | 4 / 0.68494 | 2 / 7.41824 | 1 / 0.03175 | 2 / 0.97580 |
| 同题 · [洗涤与贴身](../knowledge/return_apparel.md)“已洗涤…不适用无理由” | 2 / 0.72566 | 5 / 5.28249 | 2 / 0.03151 | 3 / 0.95479 |
| 新疆附加费 · [包邮门槛](../knowledge/shipping.md)“偏远地区加收 8 元偏远附加费” | 1 / 0.72691 | 1 / 21.3998 | 1 / 0.03279 | 2 / 0.99877 |
| 同题 · [包邮券](../knowledge/coupons.md)“不可抵偏远附加费” | 3 / 0.63626 | 2 / 15.28610 | 2 / 0.03200 | 1 / 0.99904 |

- **精确词和口语**。r023 的 `NEW10` 也出现在秒杀政策，BM25 第一名是秒杀。融合后新客券排首位。r031 的私拆关键词使实际支持“不在保”的段落从 Dense 第五升到融合第一。r021“进水了能保修吗”中，C 的标注文档到第五才出现，章节为“期限”。D 将包含“进液”的“范围”提到第一，更能直接回答问题。
- **复合问题**。r034 精排把 [size_guide](../knowledge/size_guide.md) 的“误差”从融合第五提到第一，两个标签对应的关键段各退一位。B 的 r026 前五未覆盖两篇标注，r045 前五完全未命中，扩大到八个候选才覆盖。
- **退步案例**。相对 A，C 有 7 题首个相关文档倒数排名上升、2 题下降，D 有 9 题上升、2 题下降。r008“积分怎么抵钱”的标注 faq 和 r019“物流停滞多久可以找客服”的标注 shipping 均从 A 第一退至 D 第二。D 的第一名分别为 [积分有效期](../knowledge/points_expiry.md) 0.91528 和 [物流异常升级](../knowledge/logistics_exception.md) 0.99608，同样包含“100 分抵 1 元”和“停滞超过 48 小时”的关键规则。文档标签未列全支持来源是可能解释，未改原标注。
- **候选缺失**。新疆题的 `shipping_6c5f3232_00`“默认时效”才列举新疆，未进入 C 的八个候选，D 无法把它排回来。可用 `--context parent` 补入同篇证据。扩展块需另算覆盖，不能计入直接命中。

### 4.5 E 组真实改写对照（2026-12-19）

**结论**。在这 65 题和固定 Top-5 下，建议保留改写开关，默认关闭。E 比 D 增加了 171 个候选片段（按题累计），却没有改变任何一题的首位片段或首个相关文档的名次。r058 还有关键条款退出前五的情况。是否对未见问题、极短输入或歧义问题有益，仍需独立样本验证。

**实验口径**。D 沿用上次 A～D 评测的首轮结果，E 使用同一版问题、标注、知识库、BGE 与 Cross-Encoder，均为 CPU。逐题核对 65 道原问题的 Dense、BM25、RRF 候选 ID 和顺序，与 D 全部一致。E 每题通过 OpenAI 官方 Responses 调用一次 `gpt-6.2-sol`，仅发送改写指令与原问题，`store=false`。未向模型发送政策、标注或额外的新疆组合探针，未运行生成。固定原问题加至多一条改写，按原问题精排，默认子块上下文。计入回退题，分母始终为 65。

| 核对项 | 结果 |
|---|---|
| API 请求与采用 | 发起 65 次，64 次取得可用返回且执行第二条查询（98.46%）。50 次返回一条建议，14 次返回两条。无空建议或格式不合规导致的额外回退。 |
| 失败与用量 | r038“漏发了要多久补发”出现 `rewrite: RuntimeError`，只用原问题，“漏发”仍排首位。已保存记录没有更细的错误原因。未重试。成功响应累计报告 9166 tokens，失败请求没有可核对的用量，费用以账单为准。 |
| 候选覆盖 | 62 题增加候选，2 题有改写但候选完全重复，1 题回退。合并后从总计 520 块增至 691 块。不同题间不去重。 |
| 实际入选 | 19 题的 Top-5 发生变化，新增候选中 24 块进入前五。只有 r014 的新增入选片段来自标注文档，内容为“定制商品”，不能单凭文档标签认定其支持“贴身服饰洗了还能退吗”。 |
| 配对排名 | D 和 E 的首块 ID 在 65 题上逐一相同。首个相关文档的名次上升 0 题、下降 0 题、持平 65 题。剔除 r038 后其余 64 题也全部持平。 |
| 运行耗时 | E 平均检索 2580.47 ms，中位 2349.82 ms，P95 4930.98 ms。改写均值 2041.49 ms，约占 79.1%。比 D 首轮平均多 2075.96 ms。两次运行时间不同，该差值也包含 CPU 和网络波动。 |

[逐题对照数据](phase2-e-results.json) 的 `cases` 按评测 ID 保存原始建议、实际采用的改写、可见用量、耗时、D/E 首个标注文档名次、前五块及新增块。`suggestions` 可能有两条，`rewrite` 为实际执行的一条，空值表示回退。`added` 在同题的 D 合并候选之外，`added_top5` 为其中进入 E 前五的子集。`comparison.timings_ms` 的 P95 取升序第 62 个值。此数据可直接复核，无需重新请求模型。

#### 条件保留与复合问题

逐题检查原问题和选中的改写。r013 保留“超过 7 天”和“无质量问题”，r016 保留新疆，r023 和 r065 保留 NEW10，r065 还保留 PLUS 运费券。r034、r035、r058 的建议分别拆开了两个子问题，实际只执行第一条改写。原问题始终保留，r034 的洗涤与尺码条款、r035 的拆封与变质赔付条款仍在前五。以下为 r058 的具体反例。

原问题为“跨境购能七天无理由吗清关多久”。模型建议一为“跨境购商品是否适用七天无理由退货？”，建议二为“跨境购清关需要多长时间？”。[跨境购政策](../knowledge/cross_border.md) 分开记载无理由退货与清关通常 3～7 天。

| 检索输入 | 售后排名 | 清关排名 | 默认前五是否含清关 |
|---|---:|---:|---|
| D，原问题 | 1 | 4 | 是 |
| E，原问题和建议一 | 1 | 6 | 否 |
| 额外离线对照，原问题和建议二 | 1 | 4 | 是 |

清关段在 D、E 的精排分数均约 0.75447。建议一引入的两条定制商品候选排在第 2 和第 4，挤掉了清关段。两组都已命中跨境购文档，文档级指标看不出这个变化。

本地用保存的建议一重放，前五 ID 与 E 一致。改用建议二可以恢复清关段。另一种办法是保持建议一，在 `parent` 模式下补回清关段，实际证据从 755 增至 1789 字符。两项附加检查均只用本地模型，不计入 E 组。未生成或核验最终答案。该案例提示后续评测应为复合问题逐项标注必要证据。

## 5. 限制与后续验收

当前 65 题已多次用于输入方式选择，样本小且文档覆盖接近上限。建议另标少量关键段落、必要条件及可替代来源，独立观察未见问题。增加候选深度时同时记录 CPU 时间和噪声，避免单独优化文档命中率。后续可在独立问题集比较整句改写与按条件拆分，结合分项证据覆盖、时延与费用判断取舍。未新增 LangGraph、Adaptive 路由、Self-RAG、业务工具、向量数据库、缓存或 Web 服务。Phase 3 尚未启动。
