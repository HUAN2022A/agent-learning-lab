# 03 - Tool Calling

本模块实现模型原生 Tool Calling：模型只决定“要调用什么工具、传什么参数”，真正的工具执行由本地 Python 程序完成。当前阶段包含三个工具：安全计算器、当前时间查询和受限文本文件读取。

## 学习目标

- 理解 Tool Calling 与普通文本 JSON 的区别。
- 使用 Pydantic 定义并校验工具参数。
- 建立工具注册表，根据工具名查找本地实现。
- 安全执行工具，并把统一结果序列化回传给模型。
- 完成一轮“用户请求 -> 模型 tool call -> 本地执行 -> tool result -> 最终回答”。

## Tool Calling vs 文本 JSON

普通文本 JSON 是模型在回答里“写出一段 JSON”，应用需要自己猜它是不是要调用工具。Tool Calling 则是模型返回标准化的 `tool_calls` 字段，里面包含工具名、参数 JSON 和 `tool_call_id`。这让应用可以明确地区分“模型回答文本”和“模型请求本地执行工具”。

模型不会真的执行工具。它只是提出调用请求；本地程序负责校验参数、执行工具、处理错误，并把结果用 `role="tool"` 消息发回模型。

## Tool Schema 组成

每个工具通过 OpenAI-compatible schema 暴露给模型：

```json
{
  "type": "function",
  "function": {
    "name": "calculator",
    "description": "Safely evaluate basic arithmetic expressions.",
    "parameters": { "type": "object", "properties": { } }
  }
}
```

本项目用 Pydantic 模型生成 `parameters`，但 schema 只帮助模型生成更像样的参数，不等于安全边界。所有参数在执行前仍必须由 Pydantic 再校验一次。

## tool_call_id 的作用

一次模型回复可能包含多个工具调用。`tool_call_id` 是每个调用的唯一标识。本地程序回传工具结果时必须带上对应 ID：

```json
{
  "role": "tool",
  "tool_call_id": "call_abc123",
  "content": "{...serialized result...}"
}
```

这样模型才能知道每个工具结果对应哪个请求，尤其是在多个工具调用同时出现时。

## 工具结果格式

所有工具统一返回：

| 字段 | 说明 |
| --- | --- |
| `ok` | 工具是否执行成功 |
| `tool` | 工具名 |
| `data` | 成功时的结构化数据 |
| `error` | 失败时的安全错误信息 |

错误信息不会暴露 Python 堆栈或本地敏感路径。

## 已实现工具

### calculator

`calculator` 使用 Python AST 解析表达式，不使用 `eval()`。允许数字、加减乘除、幂、取模、括号和一元正负号。禁止函数调用、属性访问、变量、导入和任意代码执行。

处理的错误包括表达式过长、非法 AST 节点、除零和结果过大。

### get_current_datetime

`get_current_datetime` 接收 IANA 时区名称，例如 `UTC`、`Asia/Shanghai`。Windows 环境通过 `tzdata` 依赖提供时区数据库。非法时区会返回结构化错误。

### read_text_file

`read_text_file` 只能读取安全目录中的 UTF-8 文本文件。它会使用路径解析防止 `../` 路径穿越，限制最大文件大小，并区分文件不存在、非文件、文件过大和非 UTF-8 文本。

## 为什么工具必须本地执行

模型没有权限访问你的文件系统、计算器实现、数据库或内部服务。即使模型“说它调用了工具”，那也只是文本。真实执行必须由可信的本地程序完成，并由本地程序决定哪些工具可用、参数是否合法、结果能否回传。

## 为什么还需要 Pydantic 校验

Tool Schema 是给模型看的生成约束，不是安全机制。模型或兼容服务仍可能返回缺字段、错类型、多余字段或恶意参数。Pydantic 校验发生在执行前，是本地代码的硬边界。

本模块分别处理：

- 未知工具：返回 `unknown tool`。
- 参数 JSON 损坏：返回 `malformed tool arguments json`。
- 参数缺失或类型错误：返回 `invalid tool arguments: ...`。
- 工具内部异常：返回 `tool execution failed`。

## 安全风险与处理

- 代码执行风险：计算器只遍历 AST 白名单，不使用 `eval()`。
- 路径穿越风险：文件读取使用 `resolve()` 和目录边界检查。
- 大文件风险：文件读取限制最大字节数。
- 编码风险：只读取 UTF-8，解码失败返回结构化错误。
- 隐私风险：工具错误不包含 API Key、堆栈或敏感路径。
- 权限风险：模型不能自行访问工具，必须经注册表查找和本地执行器处理。

## 运行

从项目根目录执行：

```powershell
uv run python 03_tool_calling/demo.py
```

需要先在 `.env` 中配置 OpenAI-compatible 服务。测试不需要真实 API。

## 测试

```powershell
uv run pytest
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling tests
```

覆盖正常计算、危险表达式拒绝、除零、缺失参数、未知工具、路径穿越、文件过大、模型无工具调用直接回答，以及模型返回多个工具调用。

## 与后续模块的关系

本模块实现单轮工具调用。`04_agent_loop` 会把这里的工具执行能力扩展成多步循环，让模型可以观察工具结果后继续计划下一步。

## 当前状态

**Implemented**
