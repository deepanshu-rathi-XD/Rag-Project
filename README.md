Language: Python
ENV: Docker
TECHNIQUES: ChromaDB, fastapi, Langgraph, Streamlit

## Architecture

This project is separated into 4 distinct layers:

1. **Frontend (Streamlit)**: Complete control over LLM provider, embedding model, and retrieval parameters dynamically per session.

2. **API Layer (FastAPI)**: Exposes endpoints for chat (with streaming support), document upload, and configuration.

3. **Core Orchestration (LangGraph)**: Stateful graph managing routing between RAG flows, Tool execution, chat history and standard Response Generation.

4. **Data Layer (ChromaDB)**: Choose this as this was preferred vector db by the organisation's current project.


## Setup & Running

Docker Python Image used (small size)
**Python 3.12 slim**

### 1. Configure Environment variables
Copy the `.env.example` file to `.env` and fill out your keys:

```bash
cp .env.example .env
```

### 2. Run with Docker Compose
```bash
docker-compose up --build
```


- **FastAPI Backend:** http://localhost:8000/api
- **Streamlit Frontend:** http://localhost:8501

### 3. Usage & Sample Requests

#### Testing Locally without UI (Direct API usage)

**Upload Document**
```bash
curl -X POST "http://localhost:8000/api/upload?session_id=my_test" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your/file.txt"
```

**Set Session Config dynamically**
```bash
curl -X POST "http://localhost:8000/api/config" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "my_test",
    "config": {
      "llm": "gpt-4o",
      "embedding_model": "text-embedding-3-small",
      "chunking": "recursive",
      "chunk_size": 1000,
      "chunk_overlap": 100,
      "retrieval_k": 3,
      "temperature": 0.5
    }
}'
```

**Chat Stream endpoint**
```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "my_test", "message": "Search the web for todays weather."}'
```

## Supported LLMs
- **OpenAI:** `gpt-4o`, `gpt-4o-mini`, `gpt-4.1-mini` relying on gpt family of its easy to access and more usability

## Supported vector model
- **OpenAI:** "text-embedding-3-small" # cheap in openai's list of text embedding models.

- **HuggingFace:** "all-MiniLM-L6-v2" # for its small size and faster infrence, although there are methods we can use to inference and qunatize bigger models but sticked to this model.