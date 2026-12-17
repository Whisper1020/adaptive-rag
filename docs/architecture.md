# 项目结构与数据流

## 当前边界

| 位置 | 职责 |
|---|---|
| `src/adaptive_rag/retrieval/` | 单篇切分 `chunk_markdown`，父子索引 `load_corpus`，只取子块 `load_knowledge` |
| `knowledge/` | 版本化的 Markdown 演示政策，作为开发和测试的共同输入 |
| `tests/` | 验证包安装、真实样例切分、重叠边界、稳定编号和去重 |
| `docs/` | 记录技术路线、设计和实测结果 |
| `environment.yml` | 定义开发环境及 Python 版本 |
| `pyproject.toml` | 定义包元数据、开发依赖、pytest 与 Ruff 配置 |

## Phase 1 计划中的数据流

```text
建索引    政策文档 → 按标题切块 → 片段向量 → 带来源的索引
提问      用户问题 → 问题向量   → 相似度检索 → 候选片段
回答      问题 + 候选片段 → 模型生成 → 校验引用 → 回答与出处
```

当前已完成[文档到片段及父文档展开](chunking.md)。`load_corpus` 分别保存原始文档和去重的子块，`load_knowledge` 仍返回有序的 `list[Chunk]`。构建索引时可比较 `content`、`section_text` 和 `retrieval_text`。命中后可按需展开父文档。后续模型适配计划放在 `providers/`。

## 其他文件格式的接入思路

上游 [parse_path](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/unstructured_parser.py#L230) 在启用且可加载 Unstructured 时优先调用它，出错时 Markdown 可回退，其他格式会记录警告并跳过。上游的 [elements_to_chunks](https://github.com/JEen-wang/Adaptive-rag/blob/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval/unstructured_parser.py#L129) 忽略页眉、页脚和分页符，遇到标题更新章节，连续正文合并后分窗，表格与有文字的图片单独成块。

当前只加载 Markdown。将来用带页码和表格的 PDF、DOCX 与扫描件分别验证提取、表格保真和 OCR。保留元素的来源页码、类型和表格结构，先脱敏，再写入父块及子块。长文档按章节或页组建父块，避免提供无关整本材料。检索文本拼装、命中分组和出处记录可以共用。解析失败与跳过的文件应可追踪。

## 作为验收样例的包邮问题

「实付满 59 元，用包邮券寄到新疆还要付附加费吗？」包含三个判断。

| 要核对的条件 | 可以回查的章节 |
|---|---|
| 政策中对新疆的地区描述 | [配送说明 · 默认时效](../knowledge/shipping.md#默认时效) |
| 免基础运费的门槛和偏远附加费金额 | [配送说明 · 包邮门槛](../knowledge/shipping.md#包邮门槛) |
| 包邮券能否抵扣附加费 | [优惠券规则 · 包邮券 SHIP0](../knowledge/coupons.md#包邮券-ship0)、[偏远与岛屿配送补充](../knowledge/shipping_remote.md) |

评测时分别记录检索到的片段、模型实际看到的证据和最终引用。两段都来自配送说明时，仅核对文件名无法判断两段是否都被检索到。时效段提供了地区描述，逐个地址的收费规则仍需单独证据。
