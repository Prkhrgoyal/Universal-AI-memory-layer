from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    session_id: str | None = None
    model: str
    # Local providers such as Ollama do not need a key.
    api_key: str = ""
    messages: list[ChatMessage]


class SessionEndRequest(BaseModel):
    model: str
    api_key: str = ""


class SessionCreate(BaseModel):
    title: str = "New chat"


class SessionRead(BaseModel):
    id: str
    title: str
    summary: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class MessageRead(BaseModel):
    id: str
    session_id: str
    role: str
    model: str
    content: str
    timestamp: datetime

    model_config = {"from_attributes": True}


class SettingsPayload(BaseModel):
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""


class SessionSummary(BaseModel):
    """The durable, JSON-only memory representation of one conversation."""

    topics: list[str] = []
    concepts: list[str] = []
    gaps: list[str] = []
