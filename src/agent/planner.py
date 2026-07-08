"""
planner.py - Agent Planner

Phân tích yêu cầu và tạo kế hoạch thực hiện trước khi bắt đầu vòng lặp.

Planner giúp:
- Đánh giá độ phức tạp của nhiệm vụ
- Xác định tools cần dùng
- Ước tính số bước cần thiết
- Giảm vòng lặp không cần thiết
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.utils.logger import get_logger
from src.utils.helpers import safe_json_loads, extract_json_from_text

if TYPE_CHECKING:
    from src.models.llm_client import LLMClient, Message
    from src.tools.base import BaseTool

logger = get_logger(__name__)


@dataclass
class Plan:
    """Kế hoạch thực hiện do Planner tạo ra."""
    goal: str
    complexity: str = "moderate"  # simple | moderate | complex
    steps: list[dict] = field(default_factory=list)
    estimated_iterations: int = 5
    tools_needed: list[str] = field(default_factory=list)
    notes: str = ""
    raw_response: str = ""

    @property
    def is_simple(self) -> bool:
        return self.complexity == "simple"

    def to_summary(self) -> str:
        """Tạo tóm tắt kế hoạch dạng text."""
        lines = [
            f"📋 Mục tiêu: {self.goal}",
            f"🎯 Độ phức tạp: {self.complexity}",
            f"🔧 Tools cần dùng: {', '.join(self.tools_needed) or 'Không cần'}",
            f"📊 Ước tính {self.estimated_iterations} bước",
        ]
        if self.steps:
            lines.append("\n📝 Các bước:")
            for i, step in enumerate(self.steps, 1):
                lines.append(f"  {i}. {step.get('description', '')}")
        return "\n".join(lines)


class Planner:
    """
    Agent Planner - phân tích và lập kế hoạch trước khi thực thi.
    
    Với các query đơn giản (simple), có thể bỏ qua bước planning.
    Với các query phức tạp (complex), planning giúp giảm số vòng lặp.
    """

    SIMPLE_PATTERNS = [
        "tính", "calculate", "=", "+", "-", "*", "/",
        "bao nhiêu", "how many", "what is", "là gì",
        "xin chào", "hello", "hi", "cảm ơn", "thank",
    ]

    def __init__(self, llm_client: "LLMClient", tools: list["BaseTool"]) -> None:
        self._llm = llm_client
        self._tools = tools

    async def create_plan(self, query: str) -> Plan:
        """
        Tạo kế hoạch cho query.
        
        Với query đơn giản: bỏ qua LLM, tạo simple plan.
        Với query phức tạp: gọi LLM để lập kế hoạch chi tiết.
        """
        # Fast path: query đơn giản
        if self._is_simple_query(query):
            logger.debug(f"Simple query detected, skipping planning: {query[:50]}")
            return Plan(
                goal=query,
                complexity="simple",
                estimated_iterations=2,
                steps=[{"step_id": 1, "description": "Xử lý trực tiếp"}],
            )

        # Complex path: gọi LLM để lập kế hoạch
        return await self._llm_planning(query)

    def _is_simple_query(self, query: str) -> bool:
        """Kiểm tra query có đơn giản không (không cần planning)."""
        query_lower = query.lower()
        return any(pattern in query_lower for pattern in self.SIMPLE_PATTERNS)

    async def _llm_planning(self, query: str) -> Plan:
        """Sử dụng LLM để tạo kế hoạch chi tiết."""
        from src.models.llm_client import Message

        tools_info = "\n".join(
            f"- {tool.name}: {tool.description}" for tool in self._tools
        )

        prompt = f"""Hãy phân tích yêu cầu sau và tạo kế hoạch thực hiện:

YÊU CẦU: {query}

TOOLS CÓ SẴN:
{tools_info}

Trả lời CHÍNH XÁC bằng JSON với format sau:
{{
  "goal": "Mục tiêu cụ thể",
  "complexity": "simple|moderate|complex",
  "estimated_iterations": 3,
  "tools_needed": ["tool1", "tool2"],
  "steps": [
    {{"step_id": 1, "description": "Bước 1", "tool_needed": "search"}},
    {{"step_id": 2, "description": "Bước 2", "tool_needed": null}}
  ],
  "notes": "Ghi chú thêm"
}}
"""

        try:
            messages = [Message(role="user", content=prompt)]
            response = await self._llm.generate(messages, temperature=0.3)
            raw = response.content

            plan_data = extract_json_from_text(raw) or {}

            plan = Plan(
                goal=plan_data.get("goal", query),
                complexity=plan_data.get("complexity", "moderate"),
                steps=plan_data.get("steps", []),
                estimated_iterations=plan_data.get("estimated_iterations", 5),
                tools_needed=plan_data.get("tools_needed", []),
                notes=plan_data.get("notes", ""),
                raw_response=raw,
            )

            logger.agent(f"Kế hoạch tạo: {plan.complexity}, {len(plan.steps)} bước")  # type: ignore
            return plan

        except Exception as e:
            logger.warning(f"Planning thất bại, dùng default plan: {e}")
            return Plan(
                goal=query,
                complexity="moderate",
                estimated_iterations=5,
            )
