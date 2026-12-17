# 参考项目与复用范围

本项目基于 [JEen-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 的技术路线开展独立复现。参考版本为 [2a12a62](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8)。

以下三份演示文档原样取自该版本的 [knowledge 目录](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/knowledge)，供本项目学习和测试使用。

- [shipping.md](knowledge/shipping.md)
- [shipping_remote.md](knowledge/shipping_remote.md)
- [coupons.md](knowledge/coupons.md)

本项目的 [retrieval 模块](src/adaptive_rag/retrieval/) 参考并改写了上述版本的 [chunking.py、cleaning.py、ingest.py 与 unstructured_parser.py](https://github.com/JEen-wang/Adaptive-rag/tree/2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8/app/retrieval) 中与 Markdown 有关的逻辑，包括分类前缀、文本清理、分窗和编号规则。采用独立的片段数据结构和同步加载入口，差异见[实现说明](docs/chunking.md)。

上述复用材料适用上游 MIT 许可，随附[原始许可与版权声明](knowledge/LICENSE)。
