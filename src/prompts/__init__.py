"""
Prompts package - Quản lý tất cả prompts cho AI Agent
"""

from .system_prompts import SYSTEM_PROMPTS, get_system_prompt
from .agent_prompts import (
    REACT_PROMPT_TEMPLATE,
    PLANNING_PROMPT_TEMPLATE,
    SUMMARIZE_PROMPT_TEMPLATE,
    format_react_prompt,
    format_planning_prompt,
)

__all__ = [
    "SYSTEM_PROMPTS",
    "get_system_prompt",
    "REACT_PROMPT_TEMPLATE",
    "PLANNING_PROMPT_TEMPLATE",
    "SUMMARIZE_PROMPT_TEMPLATE",
    "format_react_prompt",
    "format_planning_prompt",
]
