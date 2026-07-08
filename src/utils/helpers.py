"""
helpers.py - Các hàm tiện ích dùng chung cho AI Agent
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from typing import Any


# ── Text Utilities ─────────────────────────────────────────

def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """
    Rút gọn văn bản nếu dài hơn max_length.
    
    >>> truncate_text("Hello World", 5)
    'Hello...'
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def clean_text(text: str) -> str:
    """Làm sạch văn bản: xóa whitespace thừa, ký tự đặc biệt."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_json_from_text(text: str) -> dict | list | None:
    """
    Trích xuất JSON từ văn bản (hữu ích khi LLM trả về JSON trong markdown).
    
    Supports: ```json ... ``` hoặc JSON thuần.
    """
    # Thử tìm JSON block trong markdown
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    match = re.search(pattern, text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Thử parse trực tiếp
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Thử tìm JSON object/array trong text
    for pattern in [r"\{[\s\S]*\}", r"\[[\s\S]*\]"]:
        match = re.search(pattern, text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                continue

    return None


# ── JSON Utilities ─────────────────────────────────────────

def safe_json_loads(text: str, default: Any = None) -> Any:
    """
    Parse JSON an toàn - trả về default nếu lỗi.
    
    >>> safe_json_loads('{"key": "value"}')
    {'key': 'value'}
    >>> safe_json_loads('invalid json', default={})
    {}
    """
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def safe_json_dumps(obj: Any, indent: int | None = None) -> str:
    """
    Serialize object sang JSON string an toàn.
    Handles non-serializable objects bằng cách convert sang str.
    """
    def default_serializer(o: Any) -> str:
        if isinstance(o, datetime):
            return o.isoformat()
        return str(o)

    return json.dumps(obj, default=default_serializer, ensure_ascii=False, indent=indent)


# ── ID & Session Utilities ─────────────────────────────────

def generate_session_id() -> str:
    """Tạo session ID duy nhất (UUID4 rút gọn)."""
    return str(uuid.uuid4()).replace("-", "")[:16]


def generate_run_id() -> str:
    """Tạo run ID duy nhất dạng: run_<timestamp>_<uuid_short>."""
    ts = int(time.time())
    uid = str(uuid.uuid4()).replace("-", "")[:8]
    return f"run_{ts}_{uid}"


# ── Time Utilities ─────────────────────────────────────────

def format_duration(seconds: float) -> str:
    """
    Format duration thành chuỗi dễ đọc.
    
    >>> format_duration(75.5)
    '1m 15.5s'
    >>> format_duration(3.14)
    '3.1s'
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    remaining = seconds % 60
    return f"{minutes}m {remaining:.1f}s"


def get_timestamp() -> str:
    """Trả về timestamp hiện tại theo ISO format."""
    return datetime.now().isoformat()


# ── Dict Utilities ─────────────────────────────────────────

def flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """
    Flatten nested dict thành flat dict với dot notation.
    
    >>> flatten_dict({"a": {"b": 1, "c": 2}})
    {'a.b': 1, 'a.c': 2}
    """
    items: list = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def deep_merge(base: dict, override: dict) -> dict:
    """
    Deep merge hai dictionary - override ưu tiên hơn base.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# ── Validation Utilities ───────────────────────────────────

def is_valid_url(url: str) -> bool:
    """Kiểm tra URL có hợp lệ không."""
    url_pattern = re.compile(
        r"^https?://"
        r"(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|"
        r"localhost|"
        r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})"
        r"(?::\d+)?"
        r"(?:/?|[/?]\S+)$",
        re.IGNORECASE,
    )
    return bool(url_pattern.match(url))


def sanitize_filename(filename: str) -> str:
    """
    Làm sạch tên file - xóa các ký tự không hợp lệ.
    """
    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)
    filename = re.sub(r"\s+", "_", filename)
    return filename[:255]  # max filename length


# ── Token Estimation ───────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """
    Ước tính số tokens trong văn bản (heuristic đơn giản).
    Rule of thumb: ~4 chars per token for English, ~2 for Vietnamese.
    """
    if not text:
        return 0
    # Rough average for mixed content
    return len(text) // 3
