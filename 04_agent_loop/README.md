# 04 - Agent Loop

本模块在 `03_tool_calling` 的基础上实现一个同步、多步、可停止、可测试的 Agent Loop。它不会引入 LangChain 或 LangGraph，而是直接展示 Agent 循环最核心的状态管理、工具执行、停止条件和轨迹记录。

## Agent Loop 流程图

```mermaid
flowchart TD
    A[接收用户输入] --> B[构造 messages 和 tool schemas]
    B --> C[调用模型]
    C --> D{模型是否请求工具?}
    D -- 否 --> E[输出最终回答]
    D -- 是 --> F[检查重复工具调用]
    F --> G[本地执行工具]
    G --> H[追加 tool result 到消息历史]
    H --> I{是否触发停止条件?}
    I -- 否 --> C
    I -- 是 --> J[返回清晰错误和执行轨迹]
```

## 已实现对象

- `AgentConfig`：最大步数、总超时、单工具超时、连续工具失败阈值、重复工具调用阈值。
- `AgentState`：消息历史、步数、连续失败次数、最近工具签名、最终答案和停止原因。
- `AgentRunner`：执行完整 Agent Loop，并支持注入 Mock LLM Client 和 Tool Registry。
- `StepResult`：一次运行的最终结果，包含是否成功、停止原因、最终答案、错误、步数和 trace。
- `AgentTrace`：记录模型请求、模型响应、工具调用、工具结果和停止事件。

## 停止条件

| 停止条件 | stop_reason | 说明 |
| --- | --- | --- |
| 模型输出最终回答 | `final_answer` | 模型没有返回 tool calls，且文本非空 |
| 达到最大步数 | `max_steps` | 防止无限循环和成本失控 |
| 达到 Agent 总超时 | `agent_timeout` | 限制一次任务的总耗时 |
| 模型请求超时 | `model_timeout` | 区分于工具超时 |
| 单工具执行超时 | `tool_timeout` | 某个工具执行过慢时停止 |
| 连续重复相同工具调用 | `repeated_tool_call` | 工具名相同且参数规范化后相同 |
| 连续工具失败超过阈值 | `tool_failures` | malformed arguments、未知工具等都计入失败 |
| 用户取消 | `user_cancelled` | 通过注入 `cancel_check` 实现 |

## 重复调用检测

重复调用签名由工具名和规范化参数组成：

```text
calculator:{"expression":"1+1"}
```

参数规范化规则：

- JSON key 排序。
- 去除无关空格。
- 保持数字和布尔类型。

因此 `{ "expression" : "1+1" }` 和 `{"expression":"1+1"}` 会被视为同一次工具调用。

## 错误恢复策略

本模块采取保守策略：

- 单次工具失败会把结构化错误作为 tool message 回传给模型，让模型有机会修复参数或换工具。
- 连续失败达到阈值后停止，避免模型不断提交坏参数。
- 重复相同工具调用达到阈值后停止，避免无意义循环。
- 模型请求异常、模型超时、工具超时和 Agent 总超时会生成明确 `StepResult`，而不是抛出堆栈给调用方。

## Tool Calling 与 Agent 的区别

Tool Calling 是一次模型回复中的能力：模型可以提出工具调用请求。本地程序执行工具，再把结果发回模型。

Agent Loop 是围绕 Tool Calling 的控制结构：它允许模型多次观察工具结果、继续请求工具、最终回答，并在过程中执行步数、超时、重复和失败控制。简单说，Tool Calling 是“动作接口”，Agent Loop 是“多步控制器”。

## 为什么需要最大步数和超时

模型可能因为提示不清、工具结果不符合预期、兼容服务行为差异或任务本身复杂而不断请求工具。如果没有最大步数和超时，Agent 可能无限循环、拖慢服务、增加成本，甚至反复访问敏感资源。工程化 Agent 必须默认有边界。

本模块使用 `ThreadPoolExecutor` 实现同步代码下的模型请求和工具执行超时，兼容 Windows，不使用 Unix-only 的 `signal.alarm`。

## 完整执行轨迹示例

```text
[llm_request] step=1
[llm_response] tool_calls=1
[tool_call] calculator:{"expression":"2+3"}
[tool_result] calculator: ok=True
[llm_request] step=2
[llm_response] tool_calls=0
[stop] final answer produced
```

对应结果：

```text
ok=True
stop_reason=final_answer
final_answer="2 + 3 = 5."
```

## 运行

从项目根目录执行：

```powershell
uv run python 04_agent_loop/demo.py
```

需要先在 `.env` 中配置 OpenAI-compatible 服务。测试不需要真实 API。

## 测试

```powershell
uv run pytest
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop tests
```

覆盖场景包括一步直接回答、单次工具调用后回答、多步工具调用、最大步数、重复调用停止、连续工具失败、模型请求异常、单工具超时、Agent 总超时和 malformed arguments。

## 与后续模块的关系

本模块提供多步控制循环。`05_rag` 可以把检索作为工具加入 Agent，`06_memory` 可以扩展状态管理，`07_langgraph` 会用图结构重写和编排类似流程。

## 当前状态

**Implemented**
