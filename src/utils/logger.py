"""
logger.py - Cấu hình logging cho AI Agent

Hỗ trợ hai format:
- text: Dễ đọc trong console với màu sắc (dùng Rich)
- json: Structured logging cho production monitoring
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Any

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# ── Rich Console Theme ─────────────────────────────────────
CUSTOM_THEME = Theme(
    {
        "info": "cyan",
        "warning": "yellow",
        "error": "bold red",
        "critical": "bold white on red",
        "debug": "dim white",
        "agent": "bold green",
        "tool": "bold magenta",
        "llm": "bold blue",
    }
)

console = Console(theme=CUSTOM_THEME, stderr=True)


class AgentLogger(logging.Logger):
    """
    Custom logger với các method tiện ích cho AI Agent.
    """

    def agent(self, msg: str, **kwargs: Any) -> None:
        """Log cho Agent actions."""
        self.info(f"[AGENT] {msg}", **kwargs)

    def tool_call(self, tool_name: str, input_data: Any, **kwargs: Any) -> None:
        """Log khi gọi một tool."""
        self.info(f"[TOOL:{tool_name}] Input: {input_data}", **kwargs)

    def tool_result(self, tool_name: str, result: Any, **kwargs: Any) -> None:
        """Log kết quả từ tool."""
        self.info(f"[TOOL:{tool_name}] Result: {str(result)[:200]}", **kwargs)

    def llm_call(self, provider: str, model: str, tokens: int = 0, **kwargs: Any) -> None:
        """Log khi gọi LLM."""
        self.debug(f"[LLM:{provider}/{model}] Tokens: {tokens}", **kwargs)

    def iteration(self, n: int, thought: str, **kwargs: Any) -> None:
        """Log mỗi vòng lặp của agent."""
        self.info(f"[ITER:{n}] {thought[:100]}", **kwargs)


def _setup_text_handler(level: str, log_file: str | None = None) -> list[logging.Handler]:
    """Tạo Rich handler cho console (text format)."""
    handlers: list[logging.Handler] = [
        RichHandler(
            console=console,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            show_path=False,
            markup=True,
        )
    ]

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(file_handler)

    return handlers


def _setup_json_handler(level: str, log_file: str | None = None) -> list[logging.Handler]:
    """Tạo JSON handler cho structured logging."""
    try:
        from pythonjsonlogger import jsonlogger

        formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    except ImportError:
        formatter = logging.Formatter(
            '{"time":"%(asctime)s","name":"%(name)s","level":"%(levelname)s","msg":"%(message)s"}',
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    handlers: list[logging.Handler] = []

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    handlers.append(stdout_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    return handlers


def setup_logging(
    level: str = "INFO",
    log_format: str = "text",
    log_file: str | None = None,
) -> None:
    """
    Khởi tạo logging toàn bộ hệ thống.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Format output ("text" hoặc "json")
        log_file: Đường dẫn file log (None = không lưu file)
    """
    # Đăng ký custom logger class
    logging.setLoggerClass(AgentLogger)

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    if log_format == "json":
        handlers = _setup_json_handler(level, log_file)
    else:
        handlers = _setup_text_handler(level, log_file)

    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True,
    )

    # Tắt noise từ các thư viện bên thứ ba
    for noisy_logger in ["httpx", "httpcore", "urllib3", "asyncio"]:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


@lru_cache(maxsize=128)
def get_logger(name: str) -> AgentLogger:
    """
    Lấy logger theo tên module.
    
    Usage:
        from src.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Hello!")
        logger.agent("Thinking...")
        logger.tool_call("search", {"query": "AI news"})
    """
    return logging.getLogger(name)  # type: ignore[return-value]
