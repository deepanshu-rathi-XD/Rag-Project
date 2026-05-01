from pydantic import BaseModel
from typing import Optional, Dict, Any
from src.config.session_config import SessionConfig

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ConfigRequest(BaseModel):
    session_id: str
    config: SessionConfig
