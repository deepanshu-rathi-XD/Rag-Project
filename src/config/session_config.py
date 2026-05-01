from pydantic import BaseModel, Field

class SessionConfig(BaseModel):
    llm: str = Field(default="gpt-4o")
    embedding_model: str = Field(default="text-embedding-3-small")
    chunking: str = Field(default="recursive")
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=50)
    retrieval_k: int = Field(default=5)
    temperature: float = Field(default=0.1)

# Simple in-memory dict for session configs
session_configs = {}
session_history = {} # Stores list of BaseMessage

def get_session_config(session_id: str) -> SessionConfig:
    return session_configs.get(session_id, SessionConfig())

def update_session_config(session_id: str, config: SessionConfig):
    session_configs[session_id] = config

def get_session_history(session_id: str) -> list:
    return session_history.get(session_id, [])

def update_session_history(session_id: str, messages: list):
    session_history[session_id] = list(messages)
