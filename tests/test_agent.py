"""
test_agent.py - Tests cho Agent Core

Test cases:
- AgentMemory: short-term và long-term storage
- AgentState: state transitions
- ToolExecutor: parse LLM response, execute tools
- Planner: simple vs complex query detection
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agent.memory import AgentMemory, ShortTermMemory, LongTermMemory
from src.agent.state import AgentState, AgentStatus, ActionRecord
from src.agent.executor import ToolExecutor, ParsedAction, ParseError
from src.agent.planner import Planner, Plan
from src.tools.calculator import CalculatorTool
from src.tools.base import ToolResult


# ── Memory Tests ───────────────────────────────────────────

class TestShortTermMemory:
    """Tests cho ShortTermMemory."""

    def test_add_and_get_messages(self) -> None:
        memory = ShortTermMemory(max_messages=10)
        memory.add_message("user", "Xin chào")
        memory.add_message("assistant", "Chào bạn!")

        messages = memory.get_messages()
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "Xin chào"

    def test_max_messages_fifo(self) -> None:
        """Test FIFO khi đạt max_messages."""
        memory = ShortTermMemory(max_messages=3)
        memory.add_message("user", "Msg 1")
        memory.add_message("user", "Msg 2")
        memory.add_message("user", "Msg 3")
        memory.add_message("user", "Msg 4")  # Sẽ đẩy Msg 1 ra

        messages = memory.get_messages()
        assert len(messages) == 3
        assert messages[0].content == "Msg 2"  # Msg 1 đã bị xóa

    def test_get_last_n_messages(self) -> None:
        memory = ShortTermMemory()
        for i in range(10):
            memory.add_message("user", f"Msg {i}")

        last_3 = memory.get_messages(last_n=3)
        assert len(last_3) == 3
        assert last_3[-1].content == "Msg 9"

    def test_clear_memory(self) -> None:
        memory = ShortTermMemory()
        memory.add_message("user", "Hello")
        memory.clear()
        assert len(memory) == 0

    def test_get_as_dict_list(self) -> None:
        memory = ShortTermMemory()
        memory.add_message("user", "Hello")
        result = memory.get_as_dict_list()
        assert isinstance(result, list)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"


class TestLongTermMemory:
    """Tests cho LongTermMemory."""

    def test_store_and_retrieve(self) -> None:
        memory = LongTermMemory()
        memory.store("user_name", "Alice", importance=0.8)
        
        value = memory.retrieve("user_name")
        assert value == "Alice"

    def test_update_existing(self) -> None:
        memory = LongTermMemory()
        memory.store("key", "old_value")
        memory.store("key", "new_value")
        
        assert memory.retrieve("key") == "new_value"

    def test_retrieve_nonexistent(self) -> None:
        memory = LongTermMemory()
        assert memory.retrieve("nonexistent") is None

    def test_search_by_tags(self) -> None:
        memory = LongTermMemory()
        memory.store("fact1", "Hà Nội là thủ đô", tags=["geography", "vietnam"])
        memory.store("fact2", "Paris là thủ đô Pháp", tags=["geography", "france"])
        memory.store("fact3", "Python là ngôn ngữ lập trình", tags=["programming"])

        results = memory.search_by_tags(["geography"])
        assert len(results) == 2

    def test_get_important_entries(self) -> None:
        memory = LongTermMemory()
        memory.store("low", "low importance", importance=0.3)
        memory.store("high", "high importance", importance=0.9)
        memory.store("critical", "critical info", importance=1.0)

        important = memory.get_important(min_importance=0.7)
        assert len(important) == 2

    def test_delete_entry(self) -> None:
        memory = LongTermMemory()
        memory.store("key", "value")
        
        deleted = memory.delete("key")
        assert deleted is True
        assert memory.retrieve("key") is None


class TestAgentMemory:
    """Tests cho AgentMemory (unified interface)."""

    def test_remember_and_recall(self) -> None:
        memory = AgentMemory()
        memory.remember("user_preference", "dark mode")
        assert memory.recall("user_preference") == "dark mode"

    def test_conversation_flow(self) -> None:
        memory = AgentMemory()
        memory.add_to_conversation("user", "Hello")
        memory.add_to_conversation("assistant", "Hi there!")

        messages = memory.get_conversation()
        assert len(messages) == 2

    def test_clear_conversation(self) -> None:
        memory = AgentMemory()
        memory.add_to_conversation("user", "Hello")
        memory.clear_conversation()
        assert len(memory.get_conversation()) == 0


# ── State Tests ────────────────────────────────────────────

class TestAgentState:
    """Tests cho AgentState."""

    def test_initial_state(self) -> None:
        state = AgentState(query="test query")
        assert state.status == AgentStatus.IDLE
        assert state.current_iteration == 0
        assert state.is_done is False

    def test_start_state(self) -> None:
        state = AgentState(query="test")
        state.start()
        assert state.status == AgentStatus.RUNNING
        assert state.is_running is True

    def test_complete_state(self) -> None:
        state = AgentState(query="test")
        state.start()
        state.complete("Đây là câu trả lời")
        assert state.status == AgentStatus.COMPLETED
        assert state.final_answer == "Đây là câu trả lời"
        assert state.is_done is True

    def test_fail_state(self) -> None:
        state = AgentState(query="test")
        state.start()
        state.fail("Something went wrong")
        assert state.status == AgentStatus.FAILED
        assert state.error_message == "Something went wrong"
        assert state.is_done is True

    def test_add_action_tracks_tools(self) -> None:
        state = AgentState(query="test")
        record = ActionRecord(
            iteration=1,
            thought="Cần tìm kiếm",
            action="search",
            action_input={"query": "AI"},
            observation="Kết quả tìm kiếm...",
        )
        state.add_action(record)
        assert state.current_iteration == 1
        assert "search" in state.tools_used

    def test_iterations_remaining(self) -> None:
        state = AgentState(query="test", max_iterations=10)
        state.current_iteration = 3
        assert state.iterations_remaining == 7

    def test_to_dict(self) -> None:
        state = AgentState(query="test", session_id="abc")
        d = state.to_dict()
        assert d["session_id"] == "abc"
        assert d["query"] == "test"
        assert "status" in d


# ── Executor Tests ─────────────────────────────────────────

class TestToolExecutor:
    """Tests cho ToolExecutor."""

    @pytest.fixture
    def executor(self) -> ToolExecutor:
        return ToolExecutor([CalculatorTool()])

    def test_parse_valid_json_response(self, executor: ToolExecutor) -> None:
        """Test parse JSON response hợp lệ."""
        response = '{"thought": "Cần tính toán", "action": "calculator", "action_input": {"expression": "2+2"}}'
        parsed = executor.parse_llm_response(response)
        assert parsed.action == "calculator"
        assert parsed.thought == "Cần tính toán"
        assert parsed.action_input == {"expression": "2+2"}

    def test_parse_json_in_markdown(self, executor: ToolExecutor) -> None:
        """Test parse JSON trong markdown code block."""
        response = '''Đây là suy nghĩ của tôi.
```json
{"thought": "Tính toán", "action": "calculator", "action_input": {"expression": "5*5"}}
```'''
        parsed = executor.parse_llm_response(response)
        assert parsed.action == "calculator"

    def test_parse_invalid_response_raises(self, executor: ToolExecutor) -> None:
        """Test response không hợp lệ raise ParseError."""
        with pytest.raises(ParseError):
            executor.parse_llm_response("This is not JSON at all")

    def test_parse_final_answer(self, executor: ToolExecutor) -> None:
        """Test parse final_answer action."""
        response = '{"thought": "Xong", "action": "final_answer", "action_input": {"answer": "Kết quả là 42"}}'
        parsed = executor.parse_llm_response(response)
        assert parsed.is_final is True

    @pytest.mark.asyncio
    async def test_execute_calculator_tool(self, executor: ToolExecutor) -> None:
        """Test thực thi calculator tool."""
        response = '{"thought": "Tính 2+2", "action": "calculator", "action_input": {"expression": "2+2"}}'
        parsed = executor.parse_llm_response(response)
        result = await executor.execute_action(parsed)
        assert result.success
        assert result.output["result"] == 4

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, executor: ToolExecutor) -> None:
        """Test gọi tool không tồn tại."""
        response = '{"thought": "x", "action": "unknown_tool", "action_input": {}}'
        parsed = executor.parse_llm_response(response)
        result = await executor.execute_action(parsed)
        assert not result.success
        assert "không tồn tại" in (result.error or "")

    def test_format_observation_success(self, executor: ToolExecutor) -> None:
        """Test format observation từ successful result."""
        tool_result = ToolResult(
            tool_name="calculator",
            success=True,
            output={"result": 42},
        )
        obs = executor.format_observation(tool_result)
        assert "calculator" in obs
        assert "42" in obs

    def test_format_observation_error(self, executor: ToolExecutor) -> None:
        """Test format observation từ error result."""
        tool_result = ToolResult(
            tool_name="search",
            success=False,
            output=None,
            error="Không tìm thấy kết quả",
        )
        obs = executor.format_observation(tool_result)
        assert "❌" in obs
        assert "search" in obs


# ── Planner Tests ──────────────────────────────────────────

class TestPlanner:
    """Tests cho Planner."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=MagicMock(
            content='{"goal": "Test", "complexity": "moderate", "steps": [], "estimated_iterations": 3, "tools_needed": [], "notes": ""}',
            total_tokens=100,
        ))
        return llm

    @pytest.fixture
    def planner(self, mock_llm: AsyncMock) -> Planner:
        return Planner(llm_client=mock_llm, tools=[CalculatorTool()])

    @pytest.mark.asyncio
    async def test_simple_query_no_llm_call(self, planner: Planner, mock_llm: AsyncMock) -> None:
        """Query đơn giản không gọi LLM."""
        plan = await planner.create_plan("tính 2 + 2")
        assert plan.is_simple
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_complex_query_calls_llm(self, planner: Planner, mock_llm: AsyncMock) -> None:
        """Query phức tạp gọi LLM để planning."""
        plan = await planner.create_plan("Phân tích xu hướng thị trường AI năm 2024")
        mock_llm.generate.assert_called_once()

    def test_plan_summary(self) -> None:
        plan = Plan(
            goal="Tìm thông tin thời tiết",
            complexity="moderate",
            steps=[{"step_id": 1, "description": "Gọi weather API"}],
            estimated_iterations=2,
            tools_needed=["weather"],
        )
        summary = plan.to_summary()
        assert "weather" in summary
        assert "moderate" in summary
