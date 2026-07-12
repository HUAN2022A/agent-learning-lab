# 06 - Memory

本模块实现 Agent 记忆的两个基础层次：短期会话窗口和可持久化的长期记忆。长期记忆复用 `05_rag` 的本地哈希向量模型，展示如何把检索思想扩展到用户偏好、事实和会话状态召回。

## 学习目标

- 区分 conversation context、short-term memory 和 long-term memory。
- 控制短期窗口大小，避免无限增长。
- 将长期记忆持久化为 JSON 快照，并支持更新、删除和清理。
- 用向量召回把相关记忆组装进 prompt context。

## 已实现对象

- `ShortTermMemory`：保留最近 N 条消息，支持清空和 Chat Completions 形状输出。
- `LongTermMemoryStore`：新增、更新、删除、查询、保存、加载和清理长期记忆。
- `MemoryManager`：组合短期和长期记忆，生成可注入 prompt 的上下文块。
- `MemoryRecord`：长期记忆数据结构，包含 tags、salience、metadata 和时间戳。
- `MemorySearchResult`：长期记忆召回结果，包含相似度分数。

## 运行

```powershell
uv run python 06_memory/demo.py
```

## 测试

```powershell
uv run pytest tests/test_memory_short_term.py tests/test_memory_long_term.py tests/test_memory_manager.py
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag 06_memory tests
```

## 当前限制

- 长期记忆写入由应用显式调用，暂未使用模型自动抽取事实。
- 冲突处理采用更新/删除 API，没有实现复杂的事实合并策略。
- JSON 持久化适合学习和小规模本地 demo，不适合作为生产数据库。
- 召回使用本地哈希向量 baseline，语义能力有限。

## 当前状态

**Implemented**
