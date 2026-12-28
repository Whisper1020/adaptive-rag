# 电商 RAG 评测数据说明

[6.4 三组系统对照](../docs/phase6.4.md) 使用锁定的 12 道 Test，三组各一次，另有 3 道 Dev 专项复测。分层抽样、运行时源文件哈希、39 份原始问答、用量与结果见 [final64](results/final64/)。[独立评分](reviews/final64.json) 在隐藏方案的情况下先对最终答复判断，核验误判字段解盲后复核。使用 python -s -m adaptive_rag.evaluation.score64 从固定记录重新统计，不会请求模型。注意 6.1 的 A～D 是检索组，6.4 的 A～C 是系统组。

## 补充评测离线复核

[最终报告](../docs/supplementary-evaluation.md) · [冻结协议](results/resume_eval/protocol.json) · [意图数据](datasets/intent_independent/cases.jsonl) · [匿名评分约定](reviews/resume-rubric.md)

在仓库根目录使用 adaptive-rag-dev 环境执行。以下命令只校验清单和读取已保存的预测、回答与评语，不重新分类、生成或调用云模型。

```powershell
python -s -m adaptive_rag.evaluation.supplement check
python -s -m adaptive_rag.evaluation.supplement score-intent
python -s -m adaptive_rag.evaluation.supplement score-generation
```

本次 A/B 为 Advanced 和 Adaptive，[40 题配对](results/resume_eval/generation/pairs.md)独立于 6.4 的三组实验。[意图矩阵](results/resume_eval/intent/analysis.md)的行是真值，列是预测。按行看有 11 类全部命中，其中 10 类也无其他类别误入。[逐题预测](results/resume_eval/intent/pairs.md)区分了初判和纠偏后的终判。

## Phase 6.1 离线数据说明

本目录保存评测数据与冻结结果。运行时默认目录仍为 [knowledge](../knowledge)，不要把本目录复制进知识库。所有新增规则为本项目合成的电商演示约定，不代表任何真实平台。

[真实小样本报告](../docs/phase6.1-live.md) 单列 12 道 Dev 对照。[原始结果](results/live61/pairs.jsonl) 按 id 与 arm 配对，[离线评语](reviews/live61.json) 保存匿名初评和解盲后的核验意见。在仓库根目录执行 `python -s -m adaptive_rag.evaluation.review_live` 可从冻结记录重新生成 [summary.json](results/live61/summary.json)，不调用 API。请保留原始文件及其哈希。

## 使用顺序

1. 在仓库根目录激活 `adaptive-rag-dev`。按 [报告](../docs/phase6.1.md) 校验快照。
2. 用 [development](datasets/development/cases.jsonl) 和 [历史探针](datasets/regression/probes.jsonl) 排查具体失败。原始 [65 题](datasets/regression/rag_eval.jsonl) 只按历史口径回归。
3. [test](datasets/test/cases.jsonl) 为隔离留出集，当前版本已做一次预验收。不要用于调参、选提示词或按题修复。日常看 [分组表](results/rc1/tables.md) 即可。人工审查前，所有结果使用 v2-rc1 标识。
4. [复核清单](reviews/checklist.md) 先由人独立核对。发现标签或政策错误时记录版本、原条款、理由、影响范围和审查人。另建新版本，保留旧快照。不要原地修改 [锁文件](manifests/lock.json) 追平结果。

## 文件与约定

| 位置 | 用途 |
|---|---|
| [phase5.json](manifests/phase5.json) | 开发前版本、未跟踪状态、参数与运行机信息 |
| [first.json](manifests/first.json) | 首批 80 篇文件的哈希、373 个子块、100 题的初检分布。第一批以后细化了部分题目措辞和引用范围，以最终锁为准 |
| [lock.json](manifests/lock.json) | V2 各文件 SHA-256、原始或模拟来源、版本、领域、关联文件、数据集与构建输入哈希。V1 是其中的 upstream 子集 |
| [policy_registry.jsonl](annotations/policy_registry.jsonl) | 二级章节对应的范围、正文要求、起算词、数字单位、可能的例外及来源。仅作索引，部分元数据和主规则在标题前言，仍以原文为准 |
| [contracts.json](reviews/contracts.json) | 29 个显式业务约束与 11 个券码的出处。compare_with 是人工对照方向，没有自动执行优先级 |
| [evidence.jsonl](annotations/evidence.jsonl) | 以独立证据 ID 保存规范化原文及区间。整段、句子或指定短语可互相重叠，不是独立事实计数 |
| [similarity.json](reviews/similarity.json) | 本地 BGE 的跨集近邻与 30 个边界问题在 V2 的近邻，供复核，不给运行时使用 |
| [answer_fixtures.json](reviews/answer_fixtures.json) | 9 条固定测试输入与脚本化 Judge 输出，仅验证接口和统计维度 |
| [regression](results/regression/) | A～D 原脚本摘要、脱敏后逐题结果与补充统计 |
| [rc1](results/rc1/) | run.json 保存时间和配置，各组 JSONL 是实际请求 trace，同行 ID 对应 .scores.jsonl 的离线判定。mapping 保存原文区间与本次分块映射。pressure 为同题压力对照 |

## 标注如何形成

新增政策先分节，确定每条规则可证明的事实，然后在 source 里写证据选择和用户问法。运行时没有文件名加序号的查表逻辑。自动生成的参考答案为抽取式事实串，供审查，不能将其精确字符串匹配当作自然语言正确率。条件保存在 conditions、原问题与引用的规则正文中。未列入必要事实的补充信息不扣完整性，新增无依据断言仍应单独检查。

- [links.json](source/links.json) 连接补充细则与相关政策，不自动把父政策当成必答。原文按与 Markdown 加载一致的 NFKC 和空白规则规范化。start 包含、end 不包含，按章节正文 Unicode 字符计数。证据以文档、版本、章节与片段原文为准，切分改变时重新求交集。多处同名章节或无法唯一定位的块应先消歧。若重新编排章节，须复审序号对应的证据，不能直接延用编号。
- [开发标注](source/development.txt) 与 [留出标注](source/test.txt) 每行依次为文件 stem、选择表达式、问题。s/m/x/h 对应单事实、同文多条、跨文、范围判断，u/c/p 对应无依据、需澄清与部分回答。r 用于回归探针。数字取本文件二级章节序号，连续数字表示多条独立事实。跨文用 stem.序号，字母后缀指该段第几句或 [指定原文](source/spans.json)。加号连接独立事实，& 要求联合支持，/ 表示替代组合，? 标可选事实，! 后列易混证据，~ 指未决需求。正式消费端读生成的 JSONL，无需自行解析表达式。
- 例如 p01 把“新疆属于偏远地区”和“偏远地区加费”组合为一个有条件事实；p10 允许定制品细则或新客券不适用条款；p04 不要求主动回答时限，p06 明确需要。引用编号合法性检查的是当前可见集合，引用内容能否支持某事实交给独立评价。
- 这里按政策组分 Dev/Test，优先保护相同事实组合。跨文引用、同品类术语和负例可以共享。没有将政策文档从检索库隔离。数据由同一助手拟定并自动校验，存在措辞、选题和标注偏差。不是独立真实客户样本，未经人工确认。
