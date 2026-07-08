"""
agent.py - AI Agent Core Loop (ReAct Framework)

Đây là "bộ não" chính của hệ thống.

Vòng lặp ReAct:
1. Nhận query từ user
2. Tạo kế hoạch (Planning)
3. Lặp:
   a. Gọi LLM để suy luận + quyết định action
   b. Parse action từ LLM response  
   c. Thực thi tool (Execute)
   d. Nhận kết quả (Observe)
   e. Kiểm tra: đã có final answer chưa?
4. Trả về kết quả

Max iterations = 15 (mặc định) để tránh vòng lặp vô hạn.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncGenerator

from src.agent.executor import ToolExecutor, ParseError
from src.agent.memory import AgentMemory
from src.agent.planner import Planner
from src.agent.state import AgentState, AgentStatus, ActionRecord
from src.models.llm_client import Message, create_llm_client
from src.prompts.agent_prompts import format_react_prompt, build_current_datetime
from src.prompts.system_prompts import get_system_prompt
from src.tools import get_default_tools
from src.utils.helpers import generate_session_id, generate_run_id, format_duration
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.models.llm_client import LLMClient
    from src.tools.base import BaseTool
    from src.utils.config import Config

logger = get_logger(__name__)


@dataclass
class AgentRunResult:
    """Kết quả đầy đủ của một agent run."""
    session_id: str
    run_id: str
    query: str
    answer: str
    status: str
    iterations: int
    tools_used: list[str]
    execution_time: float
    total_tokens: int
    error: str | None = None

    def is_success(self) -> bool:
        return self.status == "completed"

    def __str__(self) -> str:
        return (
            f"AgentResult(\n"
            f"  status={self.status}\n"
            f"  iterations={self.iterations}\n"
            f"  tools_used={self.tools_used}\n"
            f"  time={format_duration(self.execution_time)}\n"
            f"  answer={self.answer[:100]}...\n"
            f")"
        )


class Agent:
    """
    AI Agent với ReAct (Reasoning + Acting) framework.
    
    Usage:
        from src.agent import Agent
        from src.utils.config import get_config
        
        agent = Agent(config=get_config())
        result = await agent.run("Hà Nội thời tiết hôm nay thế nào?")
        print(result.answer)
    """

    VERSION = "1.0.0"

    def __init__(
        self,
        config: "Config",
        tools: list["BaseTool"] | None = None,
        llm_client: "LLMClient | None" = None,
    ) -> None:
        self.config = config

        # LLM Client
        self._llm = llm_client or create_llm_client(config)

        # Tools
        self._tools = tools or get_default_tools(config)

        # Components
        self._executor = ToolExecutor(self._tools)
        self._planner = Planner(self._llm, self._tools)

        # Sessions: session_id -> AgentMemory
        self._sessions: dict[str, AgentMemory] = {}

        logger.info(
            f"Agent v{self.VERSION} khởi tạo: "
            f"provider={config.llm_provider}, "
            f"model={config.active_model_name}, "
            f"tools={[t.name for t in self._tools]}"
        )

    def _get_or_create_memory(self, session_id: str) -> AgentMemory:
        """Lấy hoặc tạo memory cho session."""
        if session_id not in self._sessions:
            self._sessions[session_id] = AgentMemory(
                max_messages=self.config.memory_max_messages,
                persist_path=(
                    self.config.memory_persist_path
                    if self.config.memory_type == "json"
                    else None
                ),
                session_id=session_id,
            )
        return self._sessions[session_id]

    async def run(
        self,
        query: str,
        session_id: str | None = None,
        max_iterations: int | None = None,
    ) -> AgentRunResult:
        """
        Chạy agent với một query.
        
        Args:
            query: Câu hỏi hoặc nhiệm vụ của người dùng
            session_id: ID session (tạo mới nếu None)
            max_iterations: Giới hạn vòng lặp (None = dùng config)
            
        Returns:
            AgentRunResult với kết quả đầy đủ
        """
        session_id = session_id or generate_session_id()
        run_id = generate_run_id()
        max_iter = max_iterations or self.config.agent_max_iterations

        # Khởi tạo state
        state = AgentState(
            session_id=session_id,
            run_id=run_id,
            query=query,
            max_iterations=max_iter,
        )
        state.start()

        memory = self._get_or_create_memory(session_id)
        memory.add_to_conversation("user", query)

        start_time = time.time()

        logger.agent(f"[{run_id}] Bắt đầu: {query[:80]}")  # type: ignore

        try:
            # 1. Planning (cho query phức tạp)
            plan = await self._planner.create_plan(query)
            if self.config.agent_verbose and not plan.is_simple:
                logger.info(f"📋 Kế hoạch:\n{plan.to_summary()}")

            # 2. Tạo system prompt với tool descriptions
            system_prompt = get_system_prompt(
                "main",
                tools_description=self._executor.get_tools_description(),
                max_iterations=str(max_iter),
                current_datetime=build_current_datetime(),
            )

            # 3. ReAct Loop
            action_history: list[dict] = []
            last_observation = ""

            while state.current_iteration < max_iter:
                iteration = state.current_iteration + 1
                logger.iteration(iteration, f"Đang xử lý...")  # type: ignore

                # Build prompt
                user_prompt = format_react_prompt(
                    query=query,
                    action_history=action_history,
                    last_observation=last_observation,
                )

                # 3a. Gọi LLM
                messages = [Message(role="user", content=user_prompt)]
                llm_response = await self._llm.generate(
                    messages,
                    system_prompt=system_prompt,
                    temperature=self.config.agent_temperature,
                )
                state.total_llm_calls += 1
                state.total_tokens += llm_response.total_tokens

                if self.config.agent_verbose:
                    logger.debug(f"LLM response: {llm_response.content[:300]}")

                # 3b. Parse action
                try:
                    parsed_action = self._executor.parse_llm_response(
                        llm_response.content
                    )
                except ParseError as e:
                    logger.warning(f"Parse error ở iteration {iteration}: {e}")
                    last_observation = f"Lỗi parse: {e}. Hãy trả lời đúng JSON format."
                    action_history.append(
                        {
                            "thought": "Parse error",
                            "action": "parse_error",
                            "action_input": {},
                            "observation": last_observation,
                        }
                    )
                    state.add_action(
                        ActionRecord(
                            iteration=iteration,
                            thought="Parse error",
                            action="parse_error",
                            action_input={},
                            observation=last_observation,
                            tool_success=False,
                        )
                    )
                    continue

                logger.iteration(  # type: ignore
                    iteration,
                    f"Thought: {parsed_action.thought[:80]} | Action: {parsed_action.action}",
                )

                # 3c. Kiểm tra final answer
                if parsed_action.is_final:
                    final_answer = parsed_action.action_input.get("answer", "")
                    if not final_answer:
                        final_answer = parsed_action.action_input.get("value", "")
                    if not final_answer:
                        final_answer = str(parsed_action.action_input)

                    state.complete(final_answer)
                    memory.add_to_conversation("assistant", final_answer)

                    state.total_execution_time = time.time() - start_time
                    logger.agent(  # type: ignore
                        f"[{run_id}] Hoàn thành trong {format_duration(state.total_execution_time)}, "
                        f"{iteration} bước, tools: {state.tools_used}"
                    )
                    break

                # 3d. Thực thi tool
                tool_result = await self._executor.execute_action(parsed_action)
                observation = self._executor.format_observation(tool_result)
                last_observation = observation

                # Ghi lại action
                action_record = ActionRecord(
                    iteration=iteration,
                    thought=parsed_action.thought,
                    action=parsed_action.action,
                    action_input=parsed_action.action_input,
                    observation=observation,
                    tool_success=tool_result.success,
                    execution_time=tool_result.execution_time,
                )
                state.add_action(action_record)

                action_history.append(
                    {
                        "thought": parsed_action.thought,
                        "action": parsed_action.action,
                        "action_input": parsed_action.action_input,
                        "observation": observation,
                    }
                )

            # Kiểm tra max iterations
            if state.is_running:
                state.max_iter_reached()
                final_answer = (
                    f"Đã đạt giới hạn {max_iter} vòng lặp. "
                    "Dựa trên thông tin đã thu thập, tôi chưa thể đưa ra câu trả lời đầy đủ. "
                    "Hãy thử với câu hỏi cụ thể hơn."
                )
                state.final_answer = final_answer
                memory.add_to_conversation("assistant", final_answer)

        except Exception as e:
            logger.error(f"Agent lỗi không mong đợi: {e}", exc_info=True)
            state.fail(str(e))

        state.total_execution_time = time.time() - start_time

        return AgentRunResult(
            session_id=state.session_id,
            run_id=state.run_id,
            query=state.query,
            answer=state.final_answer or state.error_message or "Không có kết quả",
            status=state.status.value,
            iterations=state.current_iteration,
            tools_used=state.tools_used,
            execution_time=state.total_execution_time,
            total_tokens=state.total_tokens,
            error=state.error_message or None,
        )

    async def chat(self, session_id: str | None = None) -> None:
        """
        Interactive chat mode - chạy trong terminal.
        
        Args:
            session_id: Session ID để tiếp tục hội thoại cũ
        """
        from rich.console import Console
        from rich.panel import Panel
        from rich.prompt import Prompt
        from rich.markdown import Markdown

        console = Console()
        session_id = session_id or generate_session_id()

        console.print(
            Panel(
                f"[bold green]🤖 AI Agent v{self.VERSION}[/bold green]\n"
                f"[dim]Session: {session_id}[/dim]\n"
                "[dim]Gõ 'quit' hoặc 'exit' để thoát[/dim]",
                title="AI Agent Chat",
                border_style="green",
            )
        )

        while True:
            try:
                query = Prompt.ask("\n[bold cyan]Bạn[/bold cyan]").strip()

                if not query:
                    continue

                if query.lower() in ("quit", "exit", "thoát", "bye"):
                    console.print("[yellow]Tạm biệt! 👋[/yellow]")
                    break

                with console.status("[bold green]Đang suy nghĩ...[/bold green]"):
                    result = await self.run(query, session_id=session_id)

                console.print("\n[bold magenta]Agent[/bold magenta]:")
                console.print(Markdown(result.answer))
                console.print(
                    f"\n[dim]⏱️ {format_duration(result.execution_time)} | "
                    f"🔄 {result.iterations} bước | "
                    f"🔧 {', '.join(result.tools_used) or 'không dùng tool'}[/dim]"
                )

            except KeyboardInterrupt:
                console.print("\n[yellow]Đã dừng.[/yellow]")
                break
            except Exception as e:
                console.print(f"[red]Lỗi: {e}[/red]")

    def get_stats(self) -> dict:
        """Thống kê tổng hợp của agent."""
        return {
            "version": self.VERSION,
            "provider": self.config.llm_provider,
            "model": self.config.active_model_name,
            "tools": [t.name for t in self._tools],
            "active_sessions": len(self._sessions),
            "llm_stats": self._llm.stats,
        }
