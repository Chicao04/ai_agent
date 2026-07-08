"""
memory.py - Agent Memory Management

Hai loại bộ nhớ:
1. Short-term Memory (Working Memory): Lịch sử hội thoại hiện tại
2. Long-term Memory: Các thông tin quan trọng được lưu lâu dài

Hỗ trợ:
- In-memory: Nhanh nhất, mất khi restart
- JSON persistence: Lưu ra file, khôi phục được sau restart
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Data Classes ───────────────────────────────────────────

@dataclass
class ConversationMessage:
    """Một tin nhắn trong lịch sử hội thoại."""
    role: str          # "user" | "assistant" | "system"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = field(default_factory=dict)


@dataclass
class MemoryEntry:
    """Một mục trong long-term memory."""
    key: str
    value: Any
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    importance: float = 0.5  # 0.0 (low) đến 1.0 (critical)
    tags: list[str] = field(default_factory=list)
    access_count: int = 0


# ── Short-term Memory ──────────────────────────────────────

class ShortTermMemory:
    """
    Working memory cho một session.
    
    Lưu trữ lịch sử hội thoại với giới hạn kích thước.
    Khi đầy, tự động xóa tin nhắn cũ nhất (FIFO).
    """

    def __init__(self, max_messages: int = 50) -> None:
        self._messages: Deque[ConversationMessage] = deque(maxlen=max_messages)
        self.max_messages = max_messages

    def add_message(
        self,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> ConversationMessage:
        """Thêm tin nhắn vào memory."""
        msg = ConversationMessage(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self._messages.append(msg)
        return msg

    def add_user_message(self, content: str) -> None:
        """Shortcut: thêm tin nhắn của user."""
        self.add_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        """Shortcut: thêm tin nhắn của assistant."""
        self.add_message("assistant", content)

    def get_messages(self, last_n: int | None = None) -> list[ConversationMessage]:
        """Lấy tất cả hoặc N tin nhắn cuối."""
        messages = list(self._messages)
        if last_n is not None:
            return messages[-last_n:]
        return messages

    def get_as_dict_list(self) -> list[dict]:
        """Chuyển messages sang list of dicts (cho LLM API)."""
        return [{"role": msg.role, "content": msg.content} for msg in self._messages]

    def clear(self) -> None:
        """Xóa tất cả messages."""
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

    def is_full(self) -> bool:
        return len(self._messages) >= self.max_messages


# ── Long-term Memory ───────────────────────────────────────

class LongTermMemory:
    """
    Long-term memory lưu trữ thông tin quan trọng.
    
    Features:
    - Key-value store với metadata
    - Tìm kiếm theo tags
    - Persistence ra file JSON
    - Importance scoring
    """

    def __init__(
        self,
        persist_path: str | Path | None = None,
        session_id: str = "",
    ) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        self._persist_path = Path(persist_path) if persist_path else None
        self._session_id = session_id

        if self._persist_path:
            self._load_from_disk()

    def store(
        self,
        key: str,
        value: Any,
        importance: float = 0.5,
        tags: list[str] | None = None,
    ) -> MemoryEntry:
        """
        Lưu thông tin vào long-term memory.
        
        Args:
            key: Định danh duy nhất
            value: Giá trị cần lưu
            importance: Mức độ quan trọng (0.0 - 1.0)
            tags: Nhãn để tìm kiếm
        """
        if key in self._entries:
            # Update existing
            entry = self._entries[key]
            entry.value = value
            entry.updated_at = datetime.now().isoformat()
            entry.importance = importance
            if tags:
                entry.tags = tags
        else:
            entry = MemoryEntry(
                key=key,
                value=value,
                importance=importance,
                tags=tags or [],
            )
            self._entries[key] = entry

        logger.debug(f"Memory stored: key='{key}', importance={importance}")

        if self._persist_path:
            self._save_to_disk()

        return entry

    def retrieve(self, key: str) -> Any | None:
        """Lấy giá trị theo key."""
        entry = self._entries.get(key)
        if entry:
            entry.access_count += 1
            return entry.value
        return None

    def search_by_tags(self, tags: list[str]) -> list[MemoryEntry]:
        """Tìm kiếm entries theo tags."""
        results = []
        for entry in self._entries.values():
            if any(tag in entry.tags for tag in tags):
                results.append(entry)
        return sorted(results, key=lambda e: e.importance, reverse=True)

    def get_important(self, min_importance: float = 0.7) -> list[MemoryEntry]:
        """Lấy các entries quan trọng."""
        return [
            e for e in self._entries.values()
            if e.importance >= min_importance
        ]

    def delete(self, key: str) -> bool:
        """Xóa một entry."""
        if key in self._entries:
            del self._entries[key]
            if self._persist_path:
                self._save_to_disk()
            return True
        return False

    def _save_to_disk(self) -> None:
        """Lưu memory ra file JSON."""
        if not self._persist_path:
            return
        try:
            self._persist_path.mkdir(parents=True, exist_ok=True)
            file_path = self._persist_path / f"{self._session_id or 'default'}_memory.json"

            data = {
                key: asdict(entry)
                for key, entry in self._entries.items()
            }

            file_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.error(f"Lỗi lưu memory: {e}")

    def _load_from_disk(self) -> None:
        """Load memory từ file JSON."""
        if not self._persist_path:
            return
        try:
            file_path = self._persist_path / f"{self._session_id or 'default'}_memory.json"
            if not file_path.exists():
                return

            data = json.loads(file_path.read_text(encoding="utf-8"))
            for key, entry_data in data.items():
                self._entries[key] = MemoryEntry(**entry_data)

            logger.info(f"Đã load {len(self._entries)} memory entries từ disk")
        except Exception as e:
            logger.error(f"Lỗi load memory: {e}")

    def __len__(self) -> int:
        return len(self._entries)


# ── Unified Memory Interface ───────────────────────────────

class AgentMemory:
    """
    Interface thống nhất cho cả short-term và long-term memory.
    
    Đây là class chính mà Agent sử dụng.
    """

    def __init__(
        self,
        max_messages: int = 100,
        persist_path: str | None = None,
        session_id: str = "",
    ) -> None:
        self.short_term = ShortTermMemory(max_messages=max_messages)
        self.long_term = LongTermMemory(
            persist_path=persist_path,
            session_id=session_id,
        )
        self.session_id = session_id

    def remember(self, key: str, value: Any, **kwargs: Any) -> None:
        """Lưu vào long-term memory."""
        self.long_term.store(key, value, **kwargs)

    def recall(self, key: str) -> Any | None:
        """Lấy từ long-term memory."""
        return self.long_term.retrieve(key)

    def add_to_conversation(self, role: str, content: str) -> None:
        """Thêm vào short-term conversation history."""
        self.short_term.add_message(role, content)

    def get_conversation(self, last_n: int | None = None) -> list[dict]:
        """Lấy conversation history dưới dạng list of dicts."""
        messages = self.short_term.get_messages(last_n)
        return [{"role": m.role, "content": m.content} for m in messages]

    def clear_conversation(self) -> None:
        """Xóa short-term conversation."""
        self.short_term.clear()

    def get_context_summary(self) -> dict:
        """Tóm tắt trạng thái memory cho logging."""
        return {
            "session_id": self.session_id,
            "conversation_messages": len(self.short_term),
            "long_term_entries": len(self.long_term),
        }
