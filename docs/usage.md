# 安装、部署与命令行参考

从[项目首页](../README.md)可启动最小演示。这里保留详细参数、历史对照和可选依赖。下列命令均在仓库根目录执行。未开启云模型时可检查候选、引用及工具回执。在线问答、改写和语义核验会发送数据并产生费用，运行前请查看对应章节。

## Docker 部署

部署前请准备[首页列出的模型目录](../README.md#快速启动)。

Docker Desktop 使用 Linux 容器。把两个可加载的模型目录放在 `models/bge-small-zh-v1.5` 和 `models/bge-reranker-base`。本机已有其他位置的同名目录时，将 MODEL_DIR 指向它们的父目录。每次在同一 PowerShell 会话操作，避免打印或共享真实凭证。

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

以下两种模式任选一套。默认从基础镜像安装依赖。若本机已有以同一 pyproject.toml 构建、相同 Python 与 desk 用户布局的可信镜像，可先用相同项目名和 Compose 文件执行 `build --build-arg PYTHON_DEPS=<本地镜像> app`，然后用 `up -d --no-build --wait`。6.4 本机验收使用本轮先构建的 `adaptive64-check:local` 复用依赖。完整模式首次创建新卷时设置并妥善保存随机口令，复用已有卷时必须沿用原值。应用只在本机端口提供访问。

```powershell
# 轻量模式，SQLite、NumPy、内存
$env:APP_PORT = "8000"
docker compose -p rag-lite -f compose.yaml up --build -d --wait
```

```powershell
# 完整模式，PostgreSQL、Qdrant、Redis
$env:APP_PORT = "8001"
if (-not $env:POSTGRES_PASSWORD) { $env:POSTGRES_PASSWORD = [guid]::NewGuid().ToString("N") }
docker compose -p rag-full -f compose.yaml -f compose.full.yaml up --build -d --wait
```

打开 [轻量工作台](http://127.0.0.1:8000/) 或 [完整工作台](http://127.0.0.1:8001/)，使用上面的临时演示凭证。用以下命令核实实际后端、知识库版本和降级信息。完整模式应显示 postgresql、qdrant、redis、mcp ready，degraded 为空。

```powershell
Invoke-RestMethod "http://127.0.0.1:$env:APP_PORT/api/v1/capabilities" | ConvertTo-Json -Depth 4
```

下次先启动 Docker Engine，再对同一项目执行相同的 `up -d --wait` 命令。停止用同一组 `-p` 和 `-f` 参数加 `stop`。需要回到 V1 时把 KNOWLEDGE_DIR 设为 knowledge 并重新 `up`，更换语料请新建会话。保留数据卷，避免用清卷命令处理日常重启。服务端本地启动方式见下文。

## 数据与冻结评分复核

[离线报告](phase6.1.md) · [真实 LLM 12 题配对验收](phase6.1-live.md) · [各问题类型指标](../eval/results/rc1/tables.md) · [数据与使用说明](../eval/README.md) · [人工复核清单](../eval/reviews/checklist.md)

默认运行仍读原有 39 篇政策。独立扩充库包含 152 篇模拟政策、805 个去重子块。新增 100 道开发题和 200 道留出题，按必要事实比较检索和最终上下文。候选数据已锁定，人工确认待办。下列命令在仓库根目录使用已安装的开发环境执行，复核数据与已有排名，不会调用云端或重新采集留出题。

```powershell
python -s -m adaptive_rag.evaluation.dataset
python -s -m adaptive_rag.evaluation.final64
python -s -m adaptive_rag.evaluation.score64
```

## 从浏览器体验

先按下文安装 Python 环境，准备 Node.js 24 和本地模型。以下 PowerShell 命令在仓库根目录执行，临时凭证只保存在当前终端环境中。用 `$demo` 在自己的终端查看凭证，填入网页的登录框。请勿分享凭证或录入真实订单。

```powershell
conda activate adaptive-rag-dev
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$demo = [guid]::NewGuid().ToString("N")
$env:DEMO_TOKENS = (@{ $demo = "u_demo" } | ConvertTo-Json -Compress)
$env:ENABLE_LLM = "0"
$env:KNOWLEDGE_DIR = "knowledge_expanded"
$env:ENABLE_MCP = "1"
$env:EMBEDDING_MODEL = "./models/bge-small-zh-v1.5"
$env:RERANKER_MODEL = "./models/bge-reranker-base"
$demo
python -m uvicorn adaptive_rag.api.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

打开 [客服中心](http://127.0.0.1:8000/) 或 [接口文档](http://127.0.0.1:8000/docs)。先问「定制马克杯支持七天无理由退货吗」，再追问「那如果有裂纹呢」。另开会话查询 ORD10003，发送「帮我取消订单 ORD10003」后可在卡片上拒绝或确认。确认会改变本地模拟数据。

默认使用 SQLite、NumPy 和进程内缓存。离线政策回答展示原文摘录，业务回答来自模拟工具。查看 [实际后端](http://127.0.0.1:8000/api/v1/capabilities) 中的模型及降级情况。完整模式、部署说明、实测数据和待验项见 [Phase 5 报告](phase5.md)。

## 从一个问题开始

> 如果订单实付满 59 元，同时使用包邮券，寄到新疆还收附加费吗？

[配送说明](../knowledge/shipping.md)把地区归类和收费规则写在不同章节。默认检索的前五个片段找到了收费规则，仍会漏掉地区归类。加上 `--context parent` 可以比较补充同篇证据后，答案和引用发生了什么变化。详见[实测记录](phase1.md)。

## 安装

在仓库根目录用 PowerShell 执行。已安装的电脑日常只需激活环境。下面最后一行首次运行可能下载 BGE 模型，后续 CLI 使用本地缓存。工作台也可单独指定模型目录。

```powershell
conda env create -f environment.yml
conda activate adaptive-rag-dev
python -m pip install -e ".[dev,bge]"
python -m adaptive_rag --retrieve-only "包邮券能抵偏远附加费吗？"
```

- 基础包 `pip install -e .` 支持 Markdown 解析、BM25、上下文和生成接口。Dense、混合与精排需要 `bge`。开发测试用 `dev`。
- 默认读取当前目录下 `knowledge/` 的第一层文件。可传 `--knowledge <目录>`，不会递归扫描子目录。内置 39 篇政策均为公开演示数据，见[来源与许可](../NOTICE.md)。
- `--retrieve-only` 不调用 OpenAI。`--offline` 进一步限制为缓存模型并关闭 NLTK 自动下载。首次离线运行前请备齐模型与所需资源。

## 问答与证据

在线模式读取进程环境变量 `OPENAI_API_KEY`，也可通过 `--env-file <路径>` 指定密钥文件。向 OpenAI 官方 Responses 端点发送各阶段提示、问题和所需的预算内证据，自适应模式还可能发送分类、缺口、先前查询、草稿和核验反馈，使用 `gpt-6.2-sol`。每次问答可能产生费用，请勿输入真实订单或敏感数据。

```powershell
python -m adaptive_rag --trace "包邮券能抵偏远附加费吗？"
python -m adaptive_rag --context parent --trace "如果订单实付满59元，同时使用包邮券，寄到新疆还收附加费吗？"
python -m adaptive_rag --offline --json "NEW10 满多少能用？"
```

省略问题可连续提问，输入 `/quit` 退出。同一进程复用内存索引，每次提问独立，重启后重新索引。也可使用安装后的 `adaptive-rag` 命令。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--text-mode` | `section` | `body` 纯正文、`section` 章节与正文、`full` 加上文档标题 |
| `--top-k` | 5 | 按向量相似度取前 K 个子块 |
| `--context` | `chunk` | `parent` 可补充同篇政策的其他片段 |
| `--max-context-chars` | 4000 | 限制序列化后的证据字符数，完整保留可容纳的片段 |
| `--trace` | 关闭 | 同时显示排名和实际证据 |
| `--json` | 关闭 | 输出命中、预算内证据、回答和来源，便于程序检查 |

## Phase 2 混合检索

保留纯向量默认配置。`--retriever bm25` 只用关键词，`--retriever hybrid` 组合两路。`--recall-k 8` 控制混合模式下的各路与融合深度，`--rrf-k 60` 控制名次平滑，`--top-k 5` 限制最终条数。`--rerank` 对合并候选使用本地精排。`--rewrite` 在在线问答中额外请求一次模型，默认最多执行原问题和一条改写，`--offline` 与 `--retrieve-only` 都跳过远程改写。

```powershell
python -m adaptive_rag --offline --retriever bm25 "NEW10满多少能用"
python -m adaptive_rag --offline --retriever hybrid --trace "私拆耳机还保修吗"
python -m adaptive_rag --offline --retriever hybrid --rerank --json "积分怎么抵钱"
```

最后一条需要已缓存的 `BAAI/bge-reranker-base` 或用 `--reranker-model` 指定本地目录。缺失时保留融合顺序，检查 `trace.failures`。65 题 CPU 实测中，Dense、混合、混合加精排的首位命中分别为 53、56、58。增加真实 LLM 改写后，64 题采用改写、1 题回退，首位命中仍为 58。平均检索耗时由 0.50 秒升至 2.58 秒，改写默认关闭。详见[实验报告与付费边界](phase2.md)、[A～D 摘要](phase2-results.json)及[D/E 逐题对照](phase2-e-results.json)。

## 可选的多格式解析

```powershell
python -m pip install -e ".[bge,docs]"
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng
python examples/inspect_documents.py .\samples\policy.pdf .\samples\policy.docx
```

最后一行的文件路径请替换为本机样本。DOCX 用原生解析，PDF 和常用图片的高分辨率解析依赖 Poppler、Tesseract 及 `chi_sim`、`eng` 语言包。将命令行工具加入 PATH，运行 `pdftoppm -v` 和 `tesseract --list-langs` 核对。首次版面解析还需要本地 YOLOX 权重或可下载权重的网络。解析失败会报告出错文件。输入应为可信的公开政策，简单掩码无法保证去除所有个人信息。

## Phase 3 自适应问答

加 `--adaptive` 后由 LangGraph 在直接答复、单轮检索、多轮检索、模拟业务工具和拒答间选择。下列命令均离线。第二条需要本地 BGE 和重排权重，权重存放在独立目录时可指定 `--reranker-model`。

```powershell
python -m adaptive_rag --adaptive --offline --trace "你好"
python -m adaptive_rag --adaptive --offline --retrieve-only --json "跨境购能七天无理由吗？清关多久？"
```

在线生成请配置密钥并移除 `--offline` 与 `--retrieve-only`。一次提问可能触发多次付费请求。MULTI 默认最多查 3 轮，先展开同篇证据再判断缺口。所有自适应知识库答复都要检查引用和事实，最多纠错一次。Phase 4 另为 AGENT 分支接入本地模拟订单与物流。见[设计、逐题实验与复现方式](phase3.md)。

## Phase 4 本地模拟业务

使用独立的 SQLite 演示库。以下示例只访问本机，前两条查询不需要下载向量模型。跨进程确认需沿用同一库、用户与会话。只有明确确认才修改订单或创建售后记录。

```powershell
python -m adaptive_rag --init-db
python -m adaptive_rag --adaptive --offline --trace "查询 ORD10001 物流"
python -m adaptive_rag --adaptive --offline --enable-mcp "仓库几点截单"
$p = python -m adaptive_rag --adaptive --offline --json "帮我取消 ORD10003" | ConvertFrom-Json
$p.trace.business.pending_action
# 核对提案后仅选一条运行
# python -m adaptive_rag --confirm-action-id $p.trace.business.pending_action.action_id
# python -m adaptive_rag --reject-action-id $p.trace.business.pending_action.action_id
```

默认库位于用户主目录下的 `.adaptive-rag/demo.sqlite3`。初始化只补齐缺失记录。模拟身份参数不提供真实认证，禁止录入真实订单和个人信息。在线模式可能向 OpenAI 发送工具定义、必要的模拟业务结果和政策证据。详见[工具清单、事务、MCP 与验收](phase4.md)。

## 测试与源码

```powershell
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python examples/inspect_chunks.py
python examples/check_phase1.py
```

pytest 使用本地测试替身。最后一个脚本需要已缓存的 BGE，默认不调用云端。显式增加 `--live` 才会向 OpenAI 发送 3 次演示请求。

参见[数据流与代码入口](architecture.md)、[切分导读](chunking.md)、[开发约定](../AGENTS.md)。
