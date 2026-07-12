# 05 - RAG

本模块实现一个本地、可测试的 Retrieval-Augmented Generation 基线链路：文档切分、确定性向量化、本地索引、相似度检索、上下文组装和带引用回答。

## 学习目标

- 理解从原始文档到 chunk 的边界选择和重叠窗口。
- 使用本地 embedding baseline 建立可复现的向量索引。
- 根据相似度召回相关片段，并构造模型可使用的 grounded context。
- 生成带 source/chunk 引用的回答，并保留一个不调用模型的 extractive fallback。

## 已实现对象

- `SourceDocument`：原始文档输入，包含 `source_id`、正文和元数据。
- `DocumentChunk`：带字符范围和来源信息的可检索片段。
- `HashingEmbeddingModel`：确定性哈希词袋向量，适合离线测试和教学。
- `LocalVectorIndex`：内存索引，支持 `add_documents`、`search`、`save` 和 `load`。
- `build_context`：把检索结果转成编号上下文块。
- `answer_with_citations`：调用 OpenAI-compatible Chat Completions 生成 grounded answer。
- `extractive_answer`：不调用模型，直接返回检索片段和引用，便于测试和 demo。

## 运行

从项目根目录执行：

```powershell
uv run python 05_rag/demo.py
```

demo 会读取 `docs/*.md`，建立本地索引，然后根据输入问题返回检索片段和引用。

## 测试

```powershell
uv run pytest tests/test_rag_chunking.py tests/test_rag_index.py tests/test_rag_answering.py
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag tests
```

## 当前限制

- 当前 embedding 是本地确定性 baseline，不代表生产级语义 embedding。
- 索引为单进程内存结构，JSON 持久化适合小规模学习数据。
- `answer_with_citations` 会要求模型按 `[1]` 形式引用，但最终引用格式仍需应用侧校验。
- 尚未接入 `04_agent_loop` 的工具注册表；后续模块可以把检索封装为 Agent tool。

## 当前状态

**Implemented**
