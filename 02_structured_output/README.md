# 02 - Structured Output

## 学习目标

让自然语言响应稳定映射为经过验证的 Python 数据模型。

## 计划实现

- 使用 Pydantic 定义响应 Schema。
- 解析并验证 OpenAI 兼容服务的结构化响应。
- 清晰处理拒绝、缺字段和格式错误。

## 核心概念

JSON Schema、Pydantic 校验、类型安全、解析失败与重试策略。

## 当前状态

**Planned**

## 模块关系

承接 `01_llm_chat` 的请求基础；产出的可靠参数结构将用于 `03_tool_calling`。

