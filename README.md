# Adaptive RAG 电商智能客服系统

**Adaptive RAG for E-commerce Customer Service**

一个用模拟商城数据复现和评测检索增强生成（RAG）的电商客服项目。系统能检索政策并给出引用，结合订单回答追问，也能在用户确认后执行模拟业务操作。提供 React 工作台、FastAPI 接口和两种 Docker 部署模式。

[快速启动](#快速启动) · [Docker 部署](#docker-部署) · [六组演示](docs/demo.md) · [逐题对照](docs/phase6.4-cases.md) · [技术设计](PROJECT_HANDOFF.md)

## 关键结果

| 评测 | 结果 | 样本与条件 |
|---|---|---|
| 文档检索 | Recall@5 **98.92%**，MRR@5 **0.9671** | 扩展知识库中有必要证据的 185 道留出题 |
| 必要证据全部进入上下文 | **90.27% → 97.84%** | 同一批 185 题，固定排名和 4,000 字符预算，从子块切换至父文展开 |
| 正确且完整回答 | **94.12%**（32/34） | 40 道对照题中的 34 道完全可答题，Advanced 与 Adaptive 持平 |
| 意图识别 | Accuracy **92.86%**，Macro-F1 **0.9211** | 14 类独立模拟题，每类 10 题，共 130/140 题判对 |
| 自动化测试 | Python 373 项，前端 12 项 | 本地离线验收，见 [CI 工作流](.github/workflows/ci.yml) |

评测使用模拟商城数据与 AI 辅助标注。检索命中、证据覆盖和最终回答分别计分。[完整报告](docs/supplementary-evaluation.md)列出逐题差异、响应时间和模型消耗。

## 项目演示

> **用户**　ORD10002 还能七天无理由退货吗？

工作台先查询订单及商品明细，再用“定制商品”检索政策。这个订单中的马克杯不适用七天无理由退货，破损等质量问题仍可申请退货。展开执行详情可以核对三个只读工具的调用顺序。

![离线工作台查询模拟订单 ORD10002，展示定制品退货政策及工具执行详情](docs/assets/order.png)

截图来自本地 V2 离线服务，使用真实检索和模拟业务工具。离线答复使用原文摘录或工具模板。另见[政策引用](docs/assets/policy.png)、[待确认卡片](docs/assets/confirm.png)和[在线模型回答记录](docs/phase6.4-cases.md)。

## 核心功能

| 用户场景 | 系统行为 |
|---|---|
| “NEW10 新客券满多少才能用？” | 返回适用条款，可展开原文及片段编号 |
| “跨境商品支持七天无理由吗？清关一般多久？” | 处理多个条件，按证据缺口决定是否继续检索 |
| “那如果有裂纹呢？” | 利用会话历史补全商品指代，无法确定时先澄清 |
| “帮我取消订单 ORD10003” | 生成待确认提案。用户可拒绝，确认时服务端再次验证身份、订单状态和有效期 |

## 系统架构

```mermaid
flowchart TD
  KB["政策文档"] --> P["解析、分块、去重"]
  P --> V["BGE 向量索引"]
  P --> BM["BM25 词项索引"]
  U["React 工作台"] --> API["FastAPI · 会话与 SSE"]
  API --> G{"LangGraph 路由"}
  G -->|单轮或多轮| H["双路召回 → RRF → 精排"]
  V --> H
  BM --> H
  H --> E["单轮子块 / 多轮父文与证据评价"]
  E -->|多轮仍有缺口且可补检| H
  E -->|有可用证据| A["生成、引用核对与答案核验"]
  E -->|依据不足| X["澄清或拒答"]
  G -->|业务| T["规划与校验 → 工具执行"]
  T -->|只读| J["订单、MCP 或政策查询 → 联合回答"]
  T -->|写提案| C["等待用户确认"]
  C -->|独立确认接口| DB["事务写入、审计与幂等回执"]
```

图中突出政策和业务两条路径。直接答复、缓存、纠错及存储细节见[架构与源码导读](docs/architecture.md)。

## 核心技术设计

- **多阶段检索**　沿用文档章节切分和父文关系，Dense 与 BM25 各取候选，通过 RRF 融合名次，再由 Cross-Encoder 精排。Parent Context 在字符预算内补入同篇条款。
- **自适应问答**　LangGraph 按需进入单轮或多轮路径。多轮最多检索三轮，缺证时改写补检。独立子问题可部分回答，明确缺口并核对引用。模型核验发现不受支持的陈述时，最多纠错一次。Self-RAG 在这里指工程化反馈流程，未重新训练论文模型。
- **独立评测**　按原文证据区间判断必要事实是否可见，追踪召回、融合、精排和上下文的遗漏。最终回答另评正确性、完整性与忠实度。[评测数据和复算入口](eval/README.md)
- **业务执行**　模型或规则提出计划，代码校验工具与参数。只读工具可直接查询，写操作采用单独确认、事务和幂等回执。候选缓存不存订单、操作结果或完整回答。

## 实验与评测

默认 [V1](knowledge/) 有 **39 篇、127 块**。[V2 RC1](knowledge_expanded/) 需显式选择，含 **152 篇模拟政策、805 个去重块**。评测集包括 65 道历史回归题、100 道开发题和 200 道留出题。

### 检索到的证据够不够

V2 留出集中有 185 道题需要回答至少一个事实。[固定排名对照](eval/results/rc1/tables.md)的结果如下。

| 指标 | 结果 |
|---|---:|
| 混合检索与精排首位文档命中率 | 94.59% |
| Top-5 子块覆盖全部必要证据 | 90.27%（167/185） |
| 同一排名展开 Parent Context 后覆盖全部必要证据 | 97.84%（181/185） |

展开父文后，证据覆盖率提高 **7.57 个百分点**，平均上下文由约 616 增至 2,254 字符。该指标仅衡量证据可见性，最终回答需另行评价。

### 三组系统如何回答同一批问题

从合成留出集分层抽取 12 道题，使用同一款 `gpt-6.2-sol` 完成 36 轮问答。9 道完全可答，另 3 道分别考察部分回答、拒答和澄清。Codex 隐藏组名后评分，结果尚未经独立人工复核。

| 指标 | Naive RAG | Advanced RAG | Adaptive RAG |
|---|---:|---:|---:|
| 完全可答题正确且完整 | 7/9 | 8/9 | 9/9 |
| 整体行为符合预期 | 10/12 | 11/12 | 12/12 |
| 平均响应耗时 | 2.28 s | 2.39 s | 10.71 s |
| API 请求次数 | 12 | 12 | 57 |

相较固定混合精排，Adaptive 在企业转账题上通过首轮父文展开补齐了付款主体。跨境液体题三组均答对，Adaptive 用了 9 次请求。该小样本可用于分析成本和失败原因，尚不能证明多轮补检普遍有效。[实验方案](docs/phase6.4.md) · [逐题回答与引用](docs/phase6.4-cases.md)

**工程验收**　373 项 Python 测试、12 项前端测试和 13 项离线业务场景通过。业务场景使用规则 Planner，真实模型规划能力需单独评估。两种 Docker 模式均实际启动并验证核心链路。

### 补充评测

[完整报告与逐题分析](docs/supplementary-evaluation.md)覆盖另抽的 40 道政策题。Advanced 和 Adaptive 在 34 道完全可答题上均有 32 道正确且完整（94.12%）。Adaptive 的整体行为达标 38/40，补齐了部分条款，也出现了两次检索前误拒。两组平均耗时分别为 3.59 秒和 13.99 秒。

在 14 类、140 道独立单轮意图题上，完整流程准确率为 130/140（92.86%），Macro-F1 为 0.9211。以上均为模拟数据，采用 AI 辅助标注和评分，未与上表 12 道历史题合并，不能外推到真实客服流量。

## 技术栈

| 层次 | 主要组件 |
|---|---|
| 检索与推理 | Python 3.12、PyTorch、BGE、jieba、BM25、LangGraph |
| 服务与工具 | FastAPI、SSE、MCP stdio、SQLAlchemy、Prometheus |
| 工作台 | React、TypeScript、Vite、Vitest |
| 存储与部署 | SQLite / PostgreSQL、NumPy / Qdrant、内存 / Redis、Docker Compose |

## 快速启动

使用 Git、Conda 和 Python 3.12。下面是 PowerShell 示例。首次安装依赖需要联网，最小演示只跑 BM25，无需模型权重、API Key 或 Docker。

```powershell
git clone https://github.com/Whisper1020/adaptive-rag.git
cd adaptive-rag
conda env create -f environment.yml
conda activate adaptive-rag-dev
python -m pip install -e .
python -m adaptive_rag --offline --retriever bm25 --retrieve-only "新客券 NEW10 满多少能用？"
```

预期在 V1 知识库看到以下首条候选。后面的“实际证据”会列出满 99 减 10 等条款。

```text
1. bm25 13.3202 [coupons_2d68704d_00] 新客券 NEW10
```

### 准备网页与混合检索模型

本地工作台和 Docker 都需要 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 与 [bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base)。在仓库根目录执行以下命令，将两个模型下载到本机。已有完整目录时可跳过。仅使用 Docker 时，也可手动下载到相同路径，跳过 Python 环境安装。

```powershell
python -m pip install -e ".[dev,bge]"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='models/bge-small-zh-v1.5')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-base', local_dir='models/bge-reranker-base')"
```

离线模式使用本地检索、原文摘录和模拟业务工具。开启[在线问答](docs/usage.md)需要能访问配置模型的 OpenAI API 凭证，会发送问题和相关证据并可能产生费用。请只用模拟数据，勿将凭证提交到 Git。

### 本地工作台

安装 Node.js 24，在上面的环境里执行。默认使用 SQLite、NumPy 和进程内缓存。首次启动在本机建立模拟数据库。

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$env:EMBEDDING_MODEL = "./models/bge-small-zh-v1.5"
$env:RERANKER_MODEL = "./models/bge-reranker-base"
$env:KNOWLEDGE_DIR = "knowledge_expanded"
$env:ENABLE_LLM = "0"
$env:ENABLE_MCP = "1"
$demo = [guid]::NewGuid().ToString("N")
$env:DEMO_TOKENS = (@{ $demo = "u_demo" } | ConvertTo-Json -Compress)
$demo
python -m uvicorn adaptive_rag.api.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

用终端显示的临时凭证登录[本地工作台](http://127.0.0.1:8000/)，在[服务状态](http://127.0.0.1:8000/api/v1/capabilities)核对 V2、805 个向量点及降级信息。切回 V1 时设置 `KNOWLEDGE_DIR=knowledge` 并重启。CLI 另用 `--knowledge knowledge_expanded` 选择 V2。更多参数、在线模式的费用边界和测试命令见[使用指南](docs/usage.md)。

## Docker 部署

先准备上述两个模型目录，启动 Docker Engine（Linux 容器）。在新的 PowerShell 窗口初始化演示配置，无需本地安装前后端依赖。

```powershell
$env:MODEL_DIR = (Resolve-Path ./models).Path
$env:KNOWLEDGE_DIR = "knowledge_expanded"
$env:ENABLE_LLM = "0"
$env:OPENAI_API_KEY = ""
$env:ENABLE_MCP = "1"
$env:NUMPY_FALLBACK = "0"
$env:COMPOSE_DISABLE_ENV_FILE = "1"
$demo = [guid]::NewGuid().ToString("N")
$env:DEMO_TOKENS = (@{ $demo = "u_demo" } | ConvertTo-Json -Compress)
$demo
```

同一窗口任选一种模式。轻量模式使用 [8000 端口](http://127.0.0.1:8000/)，先停止占用该端口的本地工作台。

```powershell
$env:APP_PORT = "8000"
docker compose -p rag-lite -f compose.yaml up --build -d --wait
```

完整模式使用 [8001 端口](http://127.0.0.1:8001/)。首次创建新卷时生成并妥善保存数据库口令。已有卷需提前设置原口令。

```powershell
$env:APP_PORT = "8001"
if (-not $env:POSTGRES_PASSWORD) { $env:POSTGRES_PASSWORD = [guid]::NewGuid().ToString("N") }
docker compose -p rag-full -f compose.yaml -f compose.full.yaml up --build -d --wait
```

完整模式中 PostgreSQL 保存会话、订单与回执，Qdrant 保存向量，Redis 用于候选缓存和限流。如何核对实际后端、重启与保留数据见[部署说明](docs/usage.md#docker-部署)。

## 离线检查

激活上述 Conda 环境，安装 Node.js 24，在仓库根目录执行。测试使用本地测试替身和临时数据库，不需要下载 BGE 或提供模型密钥。

```powershell
python -m pip install -e ".[dev]" "beautifulsoup4>=4.12,<5"
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

[GitHub Actions](https://github.com/Whisper1020/adaptive-rag/actions/workflows/ci.yml) 在推送到 main 或向 main 发起拉取请求时运行以上检查。依赖安装需要网络，测试阶段不执行真实模型实验。

## 项目目录

```text
src/adaptive_rag/     解析、检索、工作流、业务工具、服务及评测代码
frontend/             React 工作台与前端测试
knowledge/            默认 V1 政策
knowledge_expanded/   V2 RC1 政策
eval/                 数据集、标注、版本清单与实验记录
examples/             检索对照与业务验收脚本
tests/                Python 回归测试
docs/                 架构、演示、阶段报告及截图
```

## 文档索引

| 阅读目标 | 入口 |
|---|---|
| 体验与复现 | [六组演示](docs/demo.md) · [使用指南](docs/usage.md) · [评测说明](eval/README.md) |
| 理解实现 | [系统架构](docs/architecture.md) · [分块导读](docs/chunking.md) · [技术设计](PROJECT_HANDOFF.md) |
| 查看开发历程 | [路线图](docs/roadmap.md) · [基础 RAG](docs/phase1.md) · [混合检索](docs/phase2.md) · [自适应工作流](docs/phase3.md) · [业务工具](docs/phase4.md) · [工程化](docs/phase5.md) |
| 复核实验 | [检索基线](docs/phase6.1.md) · [Dev 真实模型](docs/phase6.1-live.md) · [最终验收](docs/phase6.4.md) · [逐题分析](docs/phase6.4-cases.md) |

## 局限与后续方向

模拟政策和 AI 辅助标注仍待人工复核。演示身份、单 Worker 和内部 Redis 配置限本地使用，未验证生产负载或生产安全性。最终分层 Dockerfile 已复用依赖镜像运行，完全无缓存冷构建尚未验证。可选研究方向包括轻量路由、补检的独立收益和部分回答边界。

## 许可、参考与致谢

感谢 [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 提供技术路线和示例。本项目参考并改写了部分解析与检索逻辑，复用 39 篇政策和历史回归题，独立组织应用、工作流、业务确认和证据评测。详见 [NOTICE](NOTICE.md) 与[上游 MIT 许可](knowledge/LICENSE)。本项目自建部分采用 [MIT 许可](LICENSE)。
