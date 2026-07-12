"""Data models for short-term and long-term memory."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MemoryRole = Literal["system", "user", "assistant"]


class ConversationMessage(BaseModel):
    """One message retained in short-term conversation memory."""

    model_config = ConfigDict(extra="forbid")

    role: MemoryRole
    content: str = Field(min_length=1)
    created_at: datetime


class MemoryRecord(BaseModel):
    """A durable long-term memory item."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    salience: float = Field(default=0.5, ge=0, le=1)
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class MemorySearchResult(BaseModel):
    """One ranked long-term memory search result."""

    model_config = ConfigDict(extra="forbid")

    memory: MemoryRecord
    score: float = Field(ge=0, le=1)


class MemorySnapshot(BaseModel):
    """Serializable long-term memory store snapshot."""

    model_config = ConfigDict(extra="forbid")

    embedding_dimension: int
    records: list[MemoryRecord]
