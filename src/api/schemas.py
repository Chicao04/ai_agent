"""
schemas.py - Pydantic schemas cho FastAPI

Định nghĩa request/response models với validation tự động.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Request Schemas ────────────────────────────────────────

class AgentRunRequest(BaseModel):
    """Request body cho POST /api/v1/agent/run"""

    query: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Câu hỏi hoặc nhiệm vụ cho agent",
        examples=["Hà Nội thời tiết hôm nay thế nào?"],
    )
    session_id: str | None = Field(
        default=None,
        description="Session ID để tiếp tục hội thoại. None = tạo mới",
    )
    max_iterations: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Số vòng lặp tối đa",
    )
    tools: list[str] | None = Field(
        default=None,
        description="Giới hạn chỉ dùng các tools này. None = dùng tất cả",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query không được để trống")
        return v.strip()


class ChatMessage(BaseModel):
    """Một tin nhắn trong conversation."""
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1)


# ── Response Schemas ───────────────────────────────────────

class AgentRunResponse(BaseModel):
    """Response cho POST /api/v1/agent/run"""

    session_id: str
    run_id: str
    query: str
    answer: str
    status: str
    iterations: int
    tools_used: list[str]
    execution_time: float
    total_tokens: int
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ToolInfo(BaseModel):
    """Thông tin một tool."""
    name: str
    description: str
    parameters: dict[str, Any]


class ToolsListResponse(BaseModel):
    """Response cho GET /api/v1/tools"""
    total: int
    tools: list[ToolInfo]


class HealthResponse(BaseModel):
    """Response cho GET /api/v1/health"""
    status: str
    version: str
    provider: str
    model: str
    tools_count: int
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class SessionHistoryResponse(BaseModel):
    """Response cho GET /api/v1/sessions/{session_id}"""
    session_id: str
    message_count: int
    messages: list[ChatMessage]


class ErrorResponse(BaseModel):
    """Response khi có lỗi."""
    error: str
    detail: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class AgentStatsResponse(BaseModel):
    """Response cho GET /api/v1/agent/stats"""
    version: str
    provider: str
    model: str
    tools: list[str]
    active_sessions: int
    llm_stats: dict[str, Any]
