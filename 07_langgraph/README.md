# 07 - LangGraph

本模块把 `04_agent_loop` 中的手写循环迁移为 LangGraph 状态图。图节点负责模型调用和工具执行，条件边根据状态决定继续循环或结束。

## 学习目标

- 使用 `StateGraph` 表达 Agent 的状态、节点和条件边。
- 对比手写 `while` 循环与图编排在可读性、恢复和观测方面的差异。
- 保留工程边界：最大步数、重复工具调用检测、连续工具失败阈值和 trace。
- 通过可选 checkpointer 展示 LangGraph 的检查点能力入口。

## 图结构

```mermaid
flowchart TD
    A[call_model] --> B{has stop reason?}
    B -- yes --> E[END]
    B -- no, tool calls --> C[execute_tools]
    C --> D{has stop reason?}
    D -- yes --> E
    D -- no --> A
```

## 已实现对象

- `GraphAgentState`：LangGraph 运行状态，包含 messages、pending tool calls、step count、trace 和停止信息。
- `LangGraphAgentRunner`：封装图构建、调用和结果转换。
- `LangGraphRunResult`：对外返回的运行结果，形状接近 `04_agent_loop.StepResult`。
- `stream_events`：基于 LangGraph 更新事件输出 start、trace 和 final 事件。
- 可选 `enable_checkpointing=True`：使用 LangGraph `MemorySaver` 编译图。

## 运行

```powershell
uv run python 07_langgraph/demo.py
```

需要先在 `.env` 中配置 OpenAI-compatible 服务。

## 测试

```powershell
uv run pytest tests/test_langgraph_runner.py
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag 06_memory 07_langgraph 08_fastapi_service tests
```

## 当前限制

- 当前图保持同步节点执行，流式事件以节点完成为粒度，不是 token 级 streaming。
- checkpointer 作为编译选项提供，demo 中默认关闭。

## 当前状态

**Implemented**
