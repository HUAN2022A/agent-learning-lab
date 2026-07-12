# Personal Knowledge QA

本目录是一个个人本地知识问答助手：FastAPI 后端加内置静态网页，默认监听 `127.0.0.1:8010`。知识来源为本地文件夹，支持 Markdown、TXT 和 PDF。索引时会生成轻量知识图谱，问答时使用向量检索和图谱扩展共同提供上下文。

## 配置

```dotenv
KNOWLEDGE_DOCS_DIR=knowledge_docs
KNOWLEDGE_INDEX_PATH=.knowledge_qa/index.json
EMBEDDING_BACKEND=auto
EMBEDDING_MODEL=text-embedding-3-small
```

`EMBEDDING_BACKEND=auto` 会优先使用 OpenAI-compatible embedding；不可用时回退本地哈希向量。

## 运行

```powershell
uv run python knowledge_qa_app/server.py
```

打开 `http://127.0.0.1:8010`，点击“重建索引”后即可提问。

## GraphRAG

- 从 chunk 中抽取实体节点。
- 对同一 chunk 内共同出现的实体建立加权关系。
- 提问时先做向量检索，再用问题实体扩展相关节点、关系和 chunk。
- 网页侧栏会显示相关实体、关系、引用片段和相似度分数。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 网页 |
| `GET` | `/api/health` | 服务与索引状态 |
| `POST` | `/api/index` | 重建索引 |
| `POST` | `/api/ask` | 基于知识库问答 |

## 当前限制

- 第一版只面向本机个人使用，不提供登录、鉴权和公网部署配置。
- PDF 依赖文本抽取质量，扫描件或复杂版式可能需要 OCR。
- 哈希向量只是离线 fallback，语义质量不如真实 embedding。
