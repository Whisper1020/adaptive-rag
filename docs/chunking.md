# 从一篇配送政策到四个检索片段

先看[配送说明](../knowledge/shipping.md)。用户问「实付满 59 元，用包邮券寄到新疆，还要付附加费吗？」。如果检索只返回「包邮门槛」，模型可以看到偏远地区的收费规则，却看不到这份政策把新疆列在哪里。只返回「默认时效」，模型能看到地区归类，又缺少金额。

这一节的目标是把文档拆成可以分别检索、逐段引用的正文。后续再验证检索能否找齐证据。

## 1. 沿上游源码追踪一次加载

以下链接固定到上游版本 `2a12a62`。Phase 0 启动时关闭了 Unstructured，走 Markdown 分支。

| 入口 | 输入与输出 |
|---|---|
| [build_retrieval 中的加载调用](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/services/container.py#L79) | 初始化检索器时读取知识库，后续请求复用已建的索引 |
| [KnowledgeIngestor.load](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/ingest.py#L79-L100) | 枚举文件，依文件名判定类别和标题，用相对路径生成文档 ID，再逐篇解析 |
| [parse_path](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/unstructured_parser.py#L230-L286) | 启用且可用时优先走 Unstructured。Markdown 回退分支以 `utf-8-sig` 读入正文，兼容文件开头的 BOM |
| [chunk_markdown](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/chunking.py#L33-L101) | 按标题分节，节内滑窗，清理正文，跳过空片段并附上来源 |
| [dedupe_chunks](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/cleaning.py#L73) | 全库按规范化正文精确去重。跨文档的近似重复只记日志。之后上游把 `chunk.content` 列表送给嵌入模型 |

## 2. 跟着标题走一遍

[我们的分节函数](../src/adaptive_rag/ingestion/parsers/markdown.py#L13)只需要记住当前标题和暂存的正文行。初始标题为 `body`。读到普通行就暂存，遇到新标题先交出上一节，再换成新标题。文件结束时交出最后一节。

- 行首 1～3 个 `#` 后跟空白才触发分节。四级标题按正文处理。这个简单规则适合示例政策，不能完整处理代码围栏等 Markdown 语法。
- `# 配送说明` 与 `## 默认时效` 之间只有空白，因此前者没有独立片段。对照[偏远与岛屿配送补充](../knowledge/shipping_remote.md)，它的一级标题下有版本和主政策两段文字，所以会产生第 0 块。
- `## 包邮门槛` 出现时，暂存的「默认时效」正文才交给窗口函数。最后的「物流异常」由文件结束触发，漏掉收尾就会丢掉最后一条政策。

| 片段 ID | section | 正文能回答的问题 |
|---|---|---|
| `shipping_6c5f3232_00` | 默认时效 | 哪些地区被列为偏远地区，时效如何？ |
| `shipping_6c5f3232_01` | 包邮门槛 | 满多少包邮，附加费多少，包邮券能否抵扣？ |
| `shipping_6c5f3232_02` | 催发货 | 何时可以催发？ |
| `shipping_6c5f3232_03` | 物流异常 | 什么情况可以申请客服介入？ |

上游 `title` 取文件名去掉扩展名后的 `shipping`，`section` 取当前标题，`content` 只放正文。上游建向量时不会自动带上这些标题。例如[优惠券规则](../knowledge/coupons.md)的 `SHIP0` 仅出现在标题里。我们的当前实现用第一个一级标题作为 `title`，例如「配送说明」，没有时回退到文件名去掉扩展名的结果。

## 3. 一节很长怎么办

[窗口函数](../src/adaptive_rag/ingestion/chunking.py#L32)先压缩多余空行并去掉两端空白，再按 Python 字符计数。每块最多取 500 个字符，相邻窗口重叠 60 个，步长为 440。同一节有 941 个字符时，使用左闭右开的区间。

```text
第一块    [  0, 500)   500 字符
第二块    [440, 940)   500 字符
第三块    [880, 941)    61 字符
```

如果只有 940 个字符，第二块已到结尾，直接停止。重叠可以保留切点附近的上下文，也会占用后续检索预算。不同章节之间没有重叠。这里的长度是清理前的窗口长度，和模型的 token 数不同。

[清理函数](../src/adaptive_rag/ingestion/cleaning.py#L7)去掉不可见字符，做 Unicode NFKC 规范化，合并汉字之间的单换行，压缩空白。例如 `５９` 变成 `59`。正文和标题分开保存。

## 4. 区分编号、去重和版本

- **编号**取小写相对路径的 SHA-1 前八位，拼到规范化的文件名后，再附加文档内从 0 开始的序号。移动整个仓库不改变 ID。前面插入新片段会使后面的序号变化，原位改写正文也可能沿用旧 ID。
- **去重**在所有文档之间按清理后的正文保留第一条，后续片段沿用原编号。同一句话出现在多篇文档时，会丢失其他出处。我们直接用字符串集合做精确去重，省去近似重复日志。
- **版本**沿用上游默认值 `v1`。正文里的 `政策版本：2024-12-v3` 仍属于普通文本，当前没有自动提取到版本字段。

## 5. 本地运行与初版基线（6afeb03）

在项目根目录执行 `python examples/inspect_chunks.py` 可查看当前 39 篇政策去重后的全部 127 个片段。也可以直接调用两个公开入口。

```python
from pathlib import Path
from adaptive_rag.retrieval import chunk_markdown, load_knowledge

root = Path("knowledge")
path = root / "shipping.md"
chunks = chunk_markdown(path.read_text(encoding="utf-8-sig"), source=path.name)
print(chunks[1].chunk_id, chunks[1].section, chunks[1].content)
print(len(load_knowledge(root)))
```

2026-12-17 用两个独立环境对照同一份上游 39 篇 Markdown。两边均生成 156 块，精确去重后保留 127 块。30 块正文仅含同一行政策版本，保留首条后减少 29 块。最长正文只有 68 个字符，因此用[构造测试](../tests/test_chunking.py)验证 500、501、940、941 字符的窗口边界。

对照时将上游 `metadata.source` 换算为相对路径，在去重前后分别比较顺序和 10 个字段，均一致。字段为文档 ID、片段 ID、序号、文件标题、分类、章节、正文、相对来源、政策版本与解析器。新项目用不可变的 `Chunk` 保存这些信息，检索时再计算得分和排名。

对照范围限于上述语料。额外测试中，上游把仅含一行 `# Only` 的文件回退为 `body` 正文。我们的实现统一跳过无正文的章节。该基线实验只处理 Markdown。后续 PDF、图片、向量检索与生成结果见[Phase 1 实测](phase1.md)。

## 6. 用标题补充检索信息

同一个 [Chunk](../src/adaptive_rag/schemas/document.py) 提供三种输入。标题只在构造检索文本时加入，清洗过的正文仍供引用。文档和片段 ID 沿用原规则，评测的文档名用 `Path(chunk.source).stem` 获取。

2026-12-17 使用上游版本 `2a12a62` 的 BM25Retriever、jieba 和 65 道检索题。确认原库 127 个子块的 ID、顺序、正文一致，保持问题、分词和排名算法不变，仅替换输入文本。取前 5 个片段，按题目标注的文档名计算命中题数。

| 输入 | 第 1 名命中 | 前 5 至少命中一篇 | 前 5 覆盖全部标注文档 |
|---|---:|---:|---:|
| `content` 正文 | 52 | 63 | 62 |
| `section_text` 章节加正文 | 53 | 64 | 63 |
| `retrieval_text` 文档标题、章节与正文 | 52 | 64 | 62 |

r023「NEW10满多少能用」中，正确的新客券条款从第 9 名升至第 2 名。原先第 4 名的包邮券条款也属于同一文档，单看文档命中会忽略这个差异。加入章节后有 3 题首位转为命中，2 题失去首位命中。样本有限，尚未验证向量检索与最终问答效果。

## 7. 命中子块后按需展开短政策

```python
from pathlib import Path
from adaptive_rag.retrieval import load_corpus

corpus = load_corpus(Path("knowledge"))
hits = ["shipping_6c5f3232_01"]  # 模拟检索器只返回包邮门槛
for group in corpus.expand_parents(hits):
    print(group.matched_chunk_ids, group.document.content)
```

[加载函数](../src/adaptive_rag/retrieval/ingest.py)先保留原文，再给子块分窗和去重。当前一篇短政策对应一个父块，`parent_id` 等于 `document_id`。同一父块按首次命中顺序返回一次，保留命中子块的 ID。这样可以避免拼接重叠窗口产生重复内容。补充上下文中的其他段落并未被检索器直接命中。

取一次「寄新疆」历史回答的三个引用 ID 做离线回放。三段正文合计 98 个字符，没有出现「新疆」。展开对应的配送、优惠券与偏远地区政策后，原始 Markdown 合计 578 个字符，包含「新疆」，也加入了催发货等无关内容。这里比较的是字符数，未重跑生成，不能推断正确率或模型调用次数。长文档的处理思路见[架构说明](architecture.md)。
