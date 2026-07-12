# 02 - Structured Output

本模块展示三种结构化输出方案，并用 Pydantic 做二次校验、有限重试和普通文本 fallback。代码不会调用后续 Tool Calling 或 Agent Loop，只聚焦“如何把模型输出变成可信数据”。

## 学习目标

- 对比 Prompt JSON、JSON Mode 和模型原生 Structured Outputs。
- 使用 Pydantic 定义严格响应模型并拒绝坏数据。
- 在校验失败后进行有限重试，避免无限循环。
- 在结构化输出最终失败时降级为普通文本回答。
- 理解模型生成阶段约束和代码校验阶段约束的边界。

## 数据模型

`StructuredChatAnswer` 定义在 `models.py`：

| 字段 | 类型 | 约束 |
| --- | --- | --- |
| `answer` | `str` | 必填，不能为空 |
| `category` | `Literal["knowledge", "calculation", "coding", "other"]` | 必须是枚举值之一 |
| `confidence` | `float` | 必须在 0 到 1 之间 |
| `need_tool` | `bool` | 必填 |
| `reason` | `str | None` | 必填，可以为 `null`；当 `need_tool=true` 时不能为空 |

模型配置 `extra="forbid"`，因此不接受未声明字段。

## 三种结构化输出方案

### 1. Prompt JSON

普通 Prompt JSON 只是在提示词中要求模型“请输出 JSON”。它兼容性最好，几乎所有 OpenAI-compatible 服务都能使用，但约束最弱。模型仍可能输出 Markdown、解释文字、非法 JSON 或缺字段对象。

约束位置：主要发生在提示词层面，属于模型生成前的软约束；Pydantic 校验发生在代码解析后，是硬约束。

### 2. JSON Mode

JSON Mode 在请求中加入 `response_format={"type": "json_object"}`。它通常能保证输出是 JSON 对象，但不保证字段完整、枚举正确、数值范围正确，也不理解业务规则。

约束位置：JSON 语法约束发生在模型生成阶段；字段和业务规则仍由 Pydantic 在代码阶段校验。

### 3. Structured Outputs

Structured Outputs 使用 `response_format={"type": "json_schema", ...}`，把 JSON Schema 发给模型，并设置 `strict=true`。支持该能力的模型会在生成阶段尽量遵守字段、类型、必填项和禁止额外字段等约束。

约束位置：Schema 约束发生在模型生成阶段；Pydantic 仍在代码阶段做最终确认，防止兼容服务实现不完整、SDK 行为差异或业务规则遗漏。

如果兼容模型不支持 Structured Outputs，本模块会捕获 `BadRequestError` 并降级到 JSON Mode。

## Function Calling 的区别

Function Calling 也是结构化数据的一种来源，但它表达的是“模型想调用哪个工具，以及工具参数是什么”。Structured Outputs 表达的是“最终响应应该是什么数据形状”。

简单理解：

| 方案 | 更适合 |
| --- | --- |
| Structured Outputs | 提取信息、分类、生成可验证业务对象 |
| Function Calling | 让模型选择工具并生成工具参数 |

后续 `03_tool_calling` 会专门处理工具定义、参数校验和执行结果回传。

## Pydantic 校验

Pydantic 是应用代码侧的最后防线。本模块使用它处理：

- 非法 JSON 后的解析失败。
- 字段缺失。
- 枚举值非法。
- `confidence` 越界。
- 多余字段。
- `need_tool=true` 但 `reason` 为空。

校验失败不会直接崩溃。失败原因会以安全摘要保存，例如 `category: literal_error`，不会把原始提示词、API Key 或完整模型输出写入错误列表。

## 重试与 Fallback

最大重试次数从环境变量读取：

```dotenv
STRUCTURED_OUTPUT_MAX_RETRIES=2
```

总尝试次数为 `STRUCTURED_OUTPUT_MAX_RETRIES + 1`。每次失败后，会把最近的安全错误摘要放回下一次提示中，要求模型修复结构。达到最大次数仍失败时，会请求一次普通文本回答作为 fallback。

## 运行思路

当前模块提供可测试函数，不提供交互式 CLI。可在后续脚本中这样调用：

```python
from structured_chat import StructuredOutputStrategy, request_structured_answer

result = request_structured_answer(
    "Explain why retries help structured output reliability.",
    strategy=StructuredOutputStrategy.STRUCTURED_OUTPUTS,
)

if result.answer is not None:
    print(result.answer.model_dump())
else:
    print(result.fallback_text)
```

在数字编号目录中直接实验时，可先把 `02_structured_output` 加入 `PYTHONPATH`，或参考测试中的路径注入方式。

## 测试

测试全部使用 Mock，不调用真实 LLM API：

```powershell
uv run pytest
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output tests
```

覆盖场景包括正常结构化响应、非法 JSON、字段缺失、枚举非法、`confidence` 越界、多余字段、重试后成功、达到最大重试次数后的 fallback，以及 Structured Outputs 不被支持时降级到 JSON Mode。

## 当前局限

- 仅演示 Chat Completions 风格，不封装 Responses API。
- fallback 是普通文本，不再尝试转换为结构化对象。
- 重试策略只根据最近错误摘要修复，不做复杂自反思或评分。
- 没有实现流式结构化输出。
- 没有进入 Tool Calling；工具参数结构会在下一模块单独处理。

## 当前状态

**Implemented**
