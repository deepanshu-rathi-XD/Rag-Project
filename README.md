**Language:** Python
**Environment:** Docker
**Stack:** FastAPI, LangGraph, ChromaDB, Streamlit

---

## Architecture

I’ve structured the project into four layers to keep things modular and easier to reason about:

1. **Frontend (Streamlit)**
   The UI allows dynamic control over the LLM provider, embedding model, and retrieval parameters on a per-session basis. No redeploys needed for experimentation.

2. **API Layer (FastAPI)**
   Acts as the interface for everything—chat (with streaming), document uploads, and runtime configuration.

3. **Core Orchestration (LangGraph)**
   Handles the main logic using a stateful graph. It routes between RAG flows, tool execution, maintains chat history, and manages response generation.

5. **Data Layer (ChromaDB)**
   Used as the vector store. Chosen mainly because it aligns with the existing stack used in the organization’s current project.

---

## Setup & Running

The project runs in Docker using a lightweight Python base image.

**Base Image:** Python 3.12 slim

### 1. Configure environment variables

Copy the example file and add your keys:

```bash
cp .env.example .env
```

### 2. Start the application

```bash
docker-compose up --build
```

Once everything is up:

* FastAPI backend → [http://localhost:8000/api](http://localhost:8000/api)
* Streamlit frontend → [http://localhost:8501](http://localhost:8501)

---

## Usage (API Only)

You can interact directly with the backend without using the UI.

### Upload a document

```bash
curl -X POST "http://localhost:8000/api/upload?session_id=my_test" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your/file.txt"
```

### Update session configuration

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

### Chat (streaming endpoint)

```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "my_test", "message": "Search the web for todays weather."}'
```

---

## Supported LLMs

* **OpenAI:** `gpt-4o`, `gpt-4o-mini`, `gpt-4.1-mini`
  Sticking with the GPT family mainly for accessibility, stability, and ease of integration.

---

## Embedding Models

* **OpenAI:** `text-embedding-3-small`
  Chosen for its low cost and solid performance for general RAG use cases.

* **HuggingFace:** `all-MiniLM-L6-v2`
  Lightweight and fast for local inference. There are options to quantize and run larger models, but this strikes a good balance for now.
