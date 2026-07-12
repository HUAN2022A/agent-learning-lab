# Agent Learning Lab

`agent-learning-lab` 是一个渐进式学习大模型应用工程的开源仓库。项目从最小 LLM 对话出发，逐步覆盖 Structured Output、Tool Calling、Agent Loop、RAG、Memory、LangGraph 与 FastAPI 服务化，并持续补充类型检查、异常处理、测试和文档。

项目同时定位为：可复现的学习项目、便于面试官阅读的作品集，以及沉淀 Agent 工程实践的实验仓库。当前阶段只提供工程骨架和共享基础设施，不包含各学习模块的业务实现。

## 学习路线图

1. 建立 OpenAI 兼容的基础对话调用。
2. 使用 Pydantic 获得可靠的结构化输出。
3. 接入工具定义、参数校验和工具执行。
4. 自行实现可观察、可终止的 Agent Loop。
5. 增加文档处理、检索和回答溯源能力。
6. 区分并实现短期与长期记忆。
7. 使用 LangGraph 编排有状态工作流。
8. 通过 FastAPI 暴露可测试的服务接口。

## 目录结构

```text
agent-learning-lab/
├── 01_llm_chat/              # 基础 LLM 对话
├── 02_structured_output/     # 结构化输出
├── 03_tool_calling/          # 工具调用
├── 04_agent_loop/            # Agent 循环
├── 05_rag/                   # 检索增强生成
├── 06_memory/                # Agent 记忆
├── 07_langgraph/             # LangGraph 工作流
├── 08_fastapi_service/       # FastAPI 服务化
├── shared/                   # 配置、客户端、异常和日志
├── tests/                    # 自动化测试
├── docs/                     # 跨模块文档
├── scripts/                  # 开发与演示脚本
└── .github/workflows/        # GitHub Actions
```

## 环境要求

- Windows 11、Linux 或 macOS
- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- 一个 OpenAI API 或兼容服务的访问凭据（运行测试不需要）

## 安装

```powershell
git clone <repository-url>
cd agent-learning-lab
uv sync --dev
```

`uv sync --dev` 会创建 `.venv`，安装运行依赖与开发依赖，并生成或更新 `uv.lock`。

## 环境配置

复制示例配置，随后只在本地填写真实值：

```powershell
Copy-Item .env.example .env
```

| 变量 | 说明 | 示例 |
| --- | --- | --- |
| `LLM_API_KEY` | API 密钥，仅保存在本地 | `your-api-key-here` |
| `LLM_BASE_URL` | OpenAI 兼容 API 地址 | `https://api.openai.com/v1` |
| `LLM_MODEL` | 服务支持的模型名 | `gpt-4o-mini` |
| `LLM_TIMEOUT_SECONDS` | 请求超时，范围 `(0, 300]` | `30` |
| `LLM_MAX_RETRIES` | 自动重试次数，范围 `[0, 10]` | `2` |
| `KNOWLEDGE_DOCS_DIR` | 个人知识库文档目录 | `knowledge_docs` |
| `KNOWLEDGE_INDEX_PATH` | 个人知识库索引文件 | `.knowledge_qa/index.json` |
| `EMBEDDING_MODEL` | OpenAI-compatible embedding 模型名 | `text-embedding-3-small` |
| `EMBEDDING_BACKEND` | embedding 后端，`openai`、`hashing` 或 `auto` | `auto` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

配置优先从环境变量读取，也会读取项目根目录的 `.env`。测试会使用隔离的临时配置，不访问真实模型服务。

## 质量检查

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag 06_memory 07_langgraph 08_fastapi_service knowledge_qa_app tests
```

生成 HTML 覆盖率报告：

```powershell
uv run pytest --cov-report=html
```

## 模块状态

| 模块 | 主题 | 状态 |
| --- | --- | --- |
| `01_llm_chat` | 普通 LLM 对话 | Implemented |
| `02_structured_output` | Structured Output | Implemented |
| `03_tool_calling` | Tool Calling | Implemented |
| `04_agent_loop` | Agent Loop | Implemented |
| `05_rag` | RAG | Implemented |
| `06_memory` | Memory | Implemented |
| `07_langgraph` | LangGraph | Implemented |
| `08_fastapi_service` | FastAPI 服务 | Implemented |
| `knowledge_qa_app` | 个人知识问答助手 | Implemented |

## Commit 规范

采用 Conventional Commits，格式为 `<type>(optional-scope): <description>`。常用类型包括 `feat`、`fix`、`test`、`docs`、`refactor`、`chore` 和 `ci`。

示例：

```text
chore: initialize agent learning lab
feat(chat): add basic llm conversation
test(config): cover environment validation
```

每个 Commit 应聚焦一个可说明、可验证的改动，避免提交生成物、`.env` 或无关格式变化。

## Roadmap

- [x] 初始化工程骨架、共享配置、客户端工厂、日志和 CI。
- [x] 完成基础对话并记录请求与响应处理方式。
- [x] 完成结构化输出、Pydantic 校验、有限重试和文本 fallback。
- [x] 实现模型原生 Tool Calling、工具注册表、参数校验和安全工具执行。
- [x] 实现多步 Agent Loop、停止条件、超时、重复检测和轨迹记录。
- [x] 增加 RAG、Memory 与 LangGraph 编排。
- [x] 提供 FastAPI 接口、集成测试和部署说明。
- [ ] 补充架构决策记录、演示截图和性能观察。

## 安全说明

不要把真实 API Key 写入代码、测试、README、日志或 Git 历史。`.env` 已被 Git 忽略；`.env.example` 只能包含占位值。若密钥曾被提交，应立即在服务端撤销并更换，删除文件并不能消除 Git 历史中的泄露。

## License

本项目使用 [MIT License](LICENSE)。
