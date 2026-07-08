"""
executor.py - Tool Executor

Nhận kết quả từ LLM, parse action, gọi đúng tool và trả về observation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.utils.logger import get_logger
from src.utils.helpers import extract_json_from_text, safe_json_loads

if TYPE_CHECKING:
    from src.tools.base import BaseTool, ToolResult

logger = get_logger(__name__)


class ParseError(Exception):
    """Lỗi khi parse response từ LLM."""
    pass


@dataclass_like = None  # Placeholder


class ParsedAction:
    """Kết quả parse từ LLM response."""

    def __init__(
        self,
        thought: str,
        action: str,
        action_input: dict,
        raw_response: str,
    ) -> None:
        self.thought = thought
        self.action = action.lower().strip()
        self.action_input = action_input
        self.raw_response = raw_response

    @property
    def is_final(self) -> bool:
        """Kiểm tra đây có phải final_answer không."""
        return self.action in ("final_answer", "finish", "done", "answer")

    def __repr__(self) -> str:
        return f"ParsedAction(action='{self.action}', thought='{self.thought[:50]}...')"


class ToolExecutor:
    """
    Tool Executor - cầu nối giữa LLM response và Tools.
    
    Responsibilities:
    1. Parse LLM response thành ParsedAction
    2. Validate action và parameters
    3. Gọi đúng tool với đúng parameters
    4. Format observation để đưa trở lại cho LLM
    """

    def __init__(self, tools: list["BaseTool"]) -> None:
        self._tools: dict[str, "BaseTool"] = {
            tool.name: tool for tool in tools
        }
        logger.info(f"ToolExecutor khởi tạo với {len(self._tools)} tools: {list(self._tools.keys())}")

    def parse_llm_response(self, response: str) -> ParsedAction:
        """
        Parse JSON response từ LLM thành ParsedAction.
        
        Hỗ trợ:
        - JSON thuần
        - JSON trong markdown code block
        - Graceful degradation nếu format sai
        
        Raises:
            ParseError: Nếu không thể parse được response
        """
        # Thử extract JSON
        data = extract_json_from_text(response)

        if not data or not isinstance(data, dict):
            # Fallback: thử parse trực tiếp
            data = safe_json_loads(response.strip())

        if not data or not isinstance(data, dict):
            raise ParseError(
                f"Không thể parse JSON từ LLM response: {response[:200]}"
            )

        thought = data.get("thought", "")
        action = data.get("action", "")
        action_input = data.get("action_input", {})

        if not action:
            raise ParseError("LLM response thiếu trường 'action'")

        # Normalize action_input
        if isinstance(action_input, str):
            action_input = {"answer": action_input}
        elif not isinstance(action_input, dict):
            action_input = {"value": str(action_input)}

        return ParsedAction(
            thought=thought,
            action=action,
            action_input=action_input,
            raw_response=response,
        )

    async def execute_action(self, parsed_action: ParsedAction) -> "ToolResult":
        """
        Thực thi action bằng cách gọi tool tương ứng.
        
        Args:
            parsed_action: Action đã được parse từ LLM
            
        Returns:
            ToolResult từ tool, hoặc error result nếu tool không tồn tại
        """
        from src.tools.base import ToolResult

        action_name = parsed_action.action

        # Không phải tool call - final answer
        if parsed_action.is_final:
            answer = parsed_action.action_input.get("answer", "")
            return ToolResult(
                tool_name="final_answer",
                success=True,
                output=answer,
            )

        # Tìm tool
        tool = self._tools.get(action_name)
        if not tool:
            available = list(self._tools.keys())
            return ToolResult(
                tool_name=action_name,
                success=False,
                output=None,
                error=(
                    f"Tool '{action_name}' không tồn tại. "
                    f"Tools có sẵn: {available}. "
                    "Hãy dùng một trong các tools có sẵn."
                ),
            )

        # Gọi tool
        logger.tool_call(action_name, parsed_action.action_input)  # type: ignore
        result = await tool(**parsed_action.action_input)
        logger.tool_result(action_name, result.output)  # type: ignore

        return result

    def format_observation(self, tool_result: "ToolResult") -> str:
        """
        Format tool result thành observation string để đưa lại cho LLM.
        
        Observation phải:
        - Rõ ràng và đầy đủ
        - Không quá dài (tránh vượt context limit)
        - Dễ parse bởi LLM
        """
        from src.utils.helpers import truncate_text

        if tool_result.tool_name == "final_answer":
            return f"Đây là câu trả lời cuối: {tool_result.output}"

        if tool_result.is_error:
            return (
                f"❌ Tool '{tool_result.tool_name}' gặp lỗi: {tool_result.error}\n"
                "Hãy thử cách khác hoặc dùng tool khác."
            )

        result_str = tool_result.to_string()
        # Giới hạn độ dài observation
        max_len = 3000
        if len(result_str) > max_len:
            result_str = truncate_text(result_str, max_len)
            result_str += "\n[Kết quả đã bị rút gọn do quá dài]"

        return (
            f"✅ Kết quả từ tool '{tool_result.tool_name}':\n"
            f"{result_str}\n"
            f"(Thời gian: {tool_result.execution_time:.2f}s)"
        )

    def get_tools_description(self) -> str:
        """Tạo mô tả tất cả tools để đưa vào system prompt."""
        from src.prompts.agent_prompts import format_tool_descriptions
        tools_info = [tool.to_dict() for tool in self._tools.values()]
        return format_tool_descriptions(tools_info)

    def list_tools(self) -> list[dict]:
        """Liệt kê tất cả tools với metadata."""
        return [tool.to_dict() for tool in self._tools.values()]
