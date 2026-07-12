# 01 - LLM Chat

本模块实现一个最小但具备工程边界的 OpenAI-compatible 多轮对话客户端。它直接使用 OpenAI Python SDK，并复用项目的配置、客户端、异常与日志基础设施。

## 学习目标

- 理解普通 Chat Completion 从用户输入到模型响应的执行流程。
- 理解 `messages` 如何保存上下文，以及三种基础角色的职责。
- 将对话状态、API 调用和命令行交互分离。
- 使用有限历史、异常转换和 Mock 测试建立可靠的调用边界。

## 执行流程

```text
读取用户输入
    ↓
识别 /help、/history、/clear、/exit
    ↓
将普通输入追加为 user 消息
    ↓
Conversation 生成有限长度的 messages
    ↓
OpenAI SDK 调用 chat.completions.create
    ↓
将文本响应追加为 assistant 消息并展示
```

API 请求失败时，`chat.py` 会把超时、鉴权、网络、API 和未知异常转换为 `LLMRequestError`。命令行只展示安全、可理解的错误信息，然后继续接收输入。

## Messages 与角色

Chat Completion 的 `messages` 参数是按时间排序的消息列表。模型不会自动记住上一次独立请求，因此应用需要在每次请求时重新提交需要保留的历史。

| 角色 | 作用 |
| --- | --- |
| `system` | 设定助手的总体行为、语气和约束。本模块清空历史时仍保留它。 |
| `user` | 表示用户输入的问题或指令。 |
| `assistant` | 表示模型此前的回复，让后续请求具有连续上下文。 |

`Conversation` 默认最多保留 20 条非 system 消息。超过限制后按先进先出方式删除最旧消息，当前阶段不做摘要或 token 级裁剪。

## 环境配置

在项目根目录复制示例文件：

```powershell
Copy-Item .env.example .env
```

至少配置以下变量：

```dotenv
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

使用其他 OpenAI-compatible 服务时，将 `LLM_BASE_URL` 和 `LLM_MODEL` 改为服务商提供的值。不要把真实 `.env` 或 API Key 提交到 Git。

## 运行

从项目根目录执行：

```powershell
uv sync --dev
uv run python 01_llm_chat/demo.py
```

可用命令：

| 命令 | 作用 |
| --- | --- |
| `/help` | 显示命令列表 |
| `/history` | 显示当前 system、user 和 assistant 消息 |
| `/clear` | 清空对话轮次并保留 system prompt |
| `/exit` | 退出程序 |

## 使用示例

以下内容仅展示交互格式，不代表真实模型输出：

```text
Agent Learning Lab chat | model: your-model
Commands: /help, /history, /clear, /exit
You> 用一句话解释什么是上下文窗口
Assistant> <模型返回的文本会显示在这里>
You> /history
1. [system] You are a helpful assistant. Answer clearly and concisely.
2. [user] 用一句话解释什么是上下文窗口
3. [assistant] <模型返回的文本会显示在这里>
You> /exit
Bye.
```

## 测试

测试使用 Mock 客户端，不调用真实 LLM API：

```powershell
uv run pytest
uv run ruff check .
uv run mypy shared 01_llm_chat tests
```

## 当前局限

- 历史限制按消息条数计算，不按 token 数计算。
- 截断可能从一组对话的中间开始，不做成对裁剪或摘要压缩。
- 只处理文本响应，不支持流式输出、图片或音频。
- 不持久化会话，进程退出后历史丢失。
- 不实现 Structured Output、Tool Calling、RAG 或 Memory。

## 与后续模块的关系

普通对话提供消息建模和可靠 API 调用基础。`02_structured_output` 会在此基础上把自由文本约束为可验证的数据结构；`03_tool_calling` 会进一步允许模型生成工具调用请求。两者都仍依赖本模块展示的角色、上下文和请求生命周期概念。

## 当前状态

**Implemented**
