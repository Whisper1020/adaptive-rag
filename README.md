# adaptive-rag

面向电商客服的自适应检索问答项目。沿着 [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 的技术路线，从一个能追溯到原文的政策问答开始，逐步实现混合检索、策略路由、工具调用和评测。

当前处于 **Phase 1 基础 RAG**。已实现 Markdown 解析、切分、精确去重、带标题的检索文本与短文档父子分块。向量检索与回答生成尚未实现。

## 安装与验证

在项目根目录执行。首次安装用 Conda 创建 Python 3.12 环境，已有该环境时跳过第一行。

```powershell
conda env create -f environment.yml
conda activate adaptive-rag-dev
python -m pip install -e ".[dev]"
```

每次开发前激活 `adaptive-rag-dev`。可编辑安装后，修改 `src/adaptive_rag/` 下的 Python 代码可直接生效。以下检查在本地完成，无需 API 密钥或模型权重。

```powershell
python -c "import adaptive_rag; print(adaptive_rag.__version__, adaptive_rag.__file__)"
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

## 从一个问题开始

「实付满 59 元，用包邮券寄到新疆还要付附加费吗？」

这个问题涉及[配送说明](knowledge/shipping.md)里的地区与费用条款，以及[包邮券规则](knowledge/coupons.md)。第一阶段要能追踪每段证据来自哪个文件、哪个标题，并让答案引用到具体片段。

在项目根目录运行示例，查看 3 份政策生成的 11 个片段。示例还会展示带标题的检索文本，模拟命中「包邮门槛」后展开配送政策。请区分命中的子块和额外提供的上下文。

```powershell
python examples/inspect_chunks.py
```

参见[切分示例与源码导读](docs/chunking.md)、[项目架构](docs/architecture.md)、[开发路线](docs/roadmap.md)、[开发约定](AGENTS.md)和[来源说明](NOTICE.md)。
