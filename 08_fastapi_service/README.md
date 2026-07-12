# 08 - FastAPI Service

本模块把前面模块形成的 Agent 能力封装为 FastAPI 服务，提供健康检查、同步对话和 NDJSON 风格的流式响应接口。默认后端使用 `07_langgraph.LangGraphAgentRunner`，测试中可以注入 fake backend。

## 学习目标

- 用 Pydantic 定义请求/响应模型和输入校验。
- 用依赖注入隔离 API 层和 Agent 执行层。
- 将配置错误映射为清晰的 HTTP 状态码。
- 为对话接口和流式响应接口编写自动化测试。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 返回服务状态和当前模型名 |
| `POST` | `/chat` | 执行一次 Agent 对话并返回结构化结果 |
| `POST` | `/chat/stream` | 在 Agent 运行过程中返回 `application/x-ndjson` 事件流 |

`POST /chat` 请求示例：

```json
{
  "message": "Use tools if needed.",
  "thread_id": "default"
}
```

响应包含：

- `ok`
- `stop_reason`
- `answer`
- `error`
- `step_count`
- `trace`

## 运行

需要先在 `.env` 中配置 OpenAI-compatible 服务：

```powershell
uv run python 08_fastapi_service/server.py
```

服务默认监听 `http://127.0.0.1:8000`。

## 测试

```powershell
uv run pytest tests/test_fastapi_service.py
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag 06_memory 07_langgraph 08_fastapi_service tests
```

## 当前限制

- `/chat/stream` 以 Agent 节点/trace 为粒度输出事件，不是模型 token 级 streaming。
- 默认后端每次请求构建 runner，后续可加入应用生命周期级缓存和资源管理。
- 生产部署参数、认证和限流尚未纳入本学习模块。

## 当前状态

**Implemented**
