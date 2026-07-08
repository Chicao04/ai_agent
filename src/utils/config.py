"""
config.py - Quản lý cấu hình và biến môi trường cho AI Agent

Sử dụng pydantic-settings để tự động load và validate các
biến môi trường từ file .env và hệ thống.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """
    Cấu hình trung tâm cho toàn bộ AI Agent project.
    Tự động đọc từ biến môi trường và file .env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Provider ──────────────────────────────────────
    llm_provider: Literal["gemini", "openai", "anthropic"] = Field(
        default="gemini",
        description="LLM provider mặc định",
    )

    # Gemini
    gemini_api_key: str = Field(default="", description="Google Gemini API Key")
    gemini_model: str = Field(default="gemini-2.0-flash", description="Gemini model name")

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API Key")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model name")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", description="OpenAI base URL"
    )

    # Anthropic
    anthropic_api_key: str = Field(default="", description="Anthropic API Key")
    anthropic_model: str = Field(
        default="claude-3-haiku-20240307", description="Anthropic model name"
    )

    # ── Agent Configuration ────────────────────────────────
    agent_max_iterations: int = Field(default=15, ge=1, le=50)
    agent_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    agent_max_tokens: int = Field(default=4096, ge=256)
    agent_verbose: bool = Field(default=True)

    # ── Tool API Keys ──────────────────────────────────────
    serper_api_key: str = Field(default="", description="Serper.dev Search API Key")
    openweather_api_key: str = Field(default="", description="OpenWeatherMap API Key")

    # ── API Server ─────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1024, le=65535)
    api_reload: bool = Field(default=True)
    api_log_level: str = Field(default="info")
    api_secret_key: str = Field(default="change-me-in-production")
    api_allow_origins: str = Field(default="*")

    # ── Memory ─────────────────────────────────────────────
    memory_type: Literal["in_memory", "json", "redis"] = Field(default="in_memory")
    memory_max_messages: int = Field(default=100, ge=10)
    memory_persist_path: str = Field(default="data/memory")

    # ── Logging ────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_file: str = Field(default="logs/agent.log")
    log_format: Literal["json", "text"] = Field(default="text")

    # ── Embedding ──────────────────────────────────────────
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    embedding_provider: Literal["local", "openai", "gemini"] = Field(default="local")

    # ── Validators ─────────────────────────────────────────
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level phải là một trong: {valid}")
        return upper

    @property
    def active_llm_api_key(self) -> str:
        """Trả về API key của provider đang dùng."""
        mapping = {
            "gemini": self.gemini_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }
        return mapping.get(self.llm_provider, "")

    @property
    def active_model_name(self) -> str:
        """Trả về tên model của provider đang dùng."""
        mapping = {
            "gemini": self.gemini_model,
            "openai": self.openai_model,
            "anthropic": self.anthropic_model,
        }
        return mapping.get(self.llm_provider, "")

    def is_tool_available(self, tool_name: str) -> bool:
        """Kiểm tra xem một tool có API key chưa."""
        checks = {
            "search": bool(self.serper_api_key),
            "weather": bool(self.openweather_api_key),
            "calculator": True,      # Không cần API key
            "file_manager": True,    # Không cần API key
        }
        return checks.get(tool_name, False)

    def ensure_log_dir(self) -> None:
        """Đảm bảo thư mục log tồn tại."""
        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def ensure_data_dirs(self) -> None:
        """Đảm bảo các thư mục data tồn tại."""
        dirs = [self.memory_persist_path, "data/knowledge_base", "logs"]
        for d in dirs:
            os.makedirs(d, exist_ok=True)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """
    Singleton config instance - chỉ load một lần trong suốt runtime.
    
    Usage:
        from src.utils.config import get_config
        config = get_config()
    """
    config = Config()
    config.ensure_log_dir()
    config.ensure_data_dirs()
    return config
