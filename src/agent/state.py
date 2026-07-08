"""
state.py - Agent State Management

Quản lý trạng thái của Agent trong một session:
- Lịch sử hành động (action history)
- Thống kê vòng lặp
- Kết quả cuối cùng
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class AgentStatus(str, Enum):
    """Trạng thái của Agent."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    MAX_ITERATIONS = "max_iterations_reached"
    CANCELLED = "cancelled"


@dataclass
class ActionRecord:
    """Ghi lại một hành động trong vòng lặp agent."""
    iteration: int
    thought: str
    action: str
    action_input: dict[str, Any]
    observation: str
    tool_success: bool = True
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AgentState:
    """
    Trạng thái đầy đủ của một Agent run.
    
    Mỗi lần agent.run() được gọi tạo ra một AgentState mới.
    """
    # Identification
    session_id: str = ""
    run_id: str = ""
    
    # Task
    query: str = ""
    
    # Status
    status: AgentStatus = AgentStatus.IDLE
    
    # Execution
    current_iteration: int = 0
    max_iterations: int = 15
    action_history: list[ActionRecord] = field(default_factory=list)
    
    # Result
    final_answer: str = ""
    error_message: str = ""
    
    # Timing
    start_time: str = ""
    end_time: str = ""
    total_execution_time: float = 0.0
    
    # Tool usage
    tools_used: list[str] = field(default_factory=list)
    
    # LLM usage
    total_llm_calls: int = 0
    total_tokens: int = 0

    def start(self) -> None:
        """Đánh dấu bắt đầu execution."""
        self.status = AgentStatus.RUNNING
        self.start_time = datetime.now().isoformat()

    def complete(self, answer: str) -> None:
        """Đánh dấu hoàn thành với kết quả."""
        self.status = AgentStatus.COMPLETED
        self.final_answer = answer
        self.end_time = datetime.now().isoformat()

    def fail(self, error: str) -> None:
        """Đánh dấu thất bại với lý do."""
        self.status = AgentStatus.FAILED
        self.error_message = error
        self.end_time = datetime.now().isoformat()

    def max_iter_reached(self) -> None:
        """Đánh dấu đã đạt max iterations."""
        self.status = AgentStatus.MAX_ITERATIONS
        self.end_time = datetime.now().isoformat()

    def add_action(self, record: ActionRecord) -> None:
        """Thêm action record vào history."""
        self.action_history.append(record)
        self.current_iteration += 1

        # Track tool usage
        if record.action not in ("final_answer", "no_action"):
            if record.action not in self.tools_used:
                self.tools_used.append(record.action)

    @property
    def is_running(self) -> bool:
        return self.status == AgentStatus.RUNNING

    @property
    def is_done(self) -> bool:
        return self.status in (
            AgentStatus.COMPLETED,
            AgentStatus.FAILED,
            AgentStatus.MAX_ITERATIONS,
            AgentStatus.CANCELLED,
        )

    @property
    def iterations_remaining(self) -> int:
        return max(0, self.max_iterations - self.current_iteration)

    def to_dict(self) -> dict:
        """Serialize state sang dict."""
        return {
            "session_id": self.session_id,
            "run_id": self.run_id,
            "query": self.query,
            "status": self.status.value,
            "current_iteration": self.current_iteration,
            "max_iterations": self.max_iterations,
            "final_answer": self.final_answer,
            "error_message": self.error_message,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_execution_time": self.total_execution_time,
            "tools_used": self.tools_used,
            "total_llm_calls": self.total_llm_calls,
            "total_tokens": self.total_tokens,
            "action_count": len(self.action_history),
        }
