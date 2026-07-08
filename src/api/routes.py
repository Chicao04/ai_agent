"""
routes.py - FastAPI Routes cho AI Agent API

Endpoints:
- POST /api/v1/agent/run          - Chạy agent
- GET  /api/v1/agent/stats        - Thống kê agent
- GET  /api/v1/tools              - Danh sách tools
- GET  /api/v1/sessions/{id}      - Lịch sử session
- GET  /api/v1/health             - Health check
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import APIRouter, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.agent import Agent
from src.api.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AgentStatsResponse,
    ErrorResponse,
    HealthResponse,
    SessionHistoryResponse,
    ToolInfo,
    ToolsListResponse,
)
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

# Global agent instance (singleton)
_agent: Agent | None = None


def get_agent() -> Agent:
    """Dependency: lấy agent instance."""
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent chưa được khởi tạo",
        )
    return _agent


# ── Lifespan ───────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Khởi tạo và dọn dẹp resources khi startup/shutdown."""
    global _agent

    config = get_config()
    setup_logging(
        level=config.log_level,
        log_format=config.log_format,
        log_file=config.log_file,
    )

    logger.info("🚀 AI Agent API đang khởi động...")
    _agent = Agent(config=config)
    logger.info("✅ AI Agent sẵn sàng nhận requests")

    yield  # Application is running

    logger.info("👋 AI Agent API đang dừng...")
    _agent = None


# ── App Factory ────────────────────────────────────────────

def create_app() -> FastAPI:
    """Factory function tạo FastAPI app."""
    config = get_config()

    app = FastAPI(
        title="AI Agent API",
        description=(
            "REST API cho AI Agent với khả năng suy luận, lập kế hoạch "
            "và sử dụng các công cụ để giải quyết nhiệm vụ phức tạp."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # CORS
    origins = (
        config.api_allow_origins.split(",")
        if "," in config.api_allow_origins
        else [config.api_allow_origins]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    app.include_router(health_router)
    app.include_router(agent_router, prefix="/api/v1")
    app.include_router(tools_router, prefix="/api/v1")

    return app


# ── Routers ────────────────────────────────────────────────

health_router = APIRouter(tags=["Health"])
agent_router = APIRouter(prefix="/agent", tags=["Agent"])
tools_router = APIRouter(prefix="/tools", tags=["Tools"])


# ── Health Endpoints ───────────────────────────────────────

@health_router.get(
    "/api/v1/health",
    response_model=HealthResponse,
    summary="Health Check",
)
async def health_check() -> HealthResponse:
    """Kiểm tra trạng thái hoạt động của API server."""
    agent = get_agent()
    stats = agent.get_stats()
    return HealthResponse(
        status="healthy",
        version=stats["version"],
        provider=stats["provider"],
        model=stats["model"],
        tools_count=len(stats["tools"]),
    )


@health_router.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "message": "AI Agent API đang chạy 🤖",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


# ── Agent Endpoints ────────────────────────────────────────

@agent_router.post(
    "/run",
    response_model=AgentRunResponse,
    summary="Chạy Agent",
    description=(
        "Gửi một query cho Agent và nhận kết quả. "
        "Agent sẽ suy luận, dùng tools và trả về câu trả lời."
    ),
)
async def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    """
    Chạy AI Agent với query được cung cấp.
    
    - **query**: Câu hỏi hoặc nhiệm vụ
    - **session_id**: ID phiên làm việc (tùy chọn, tạo mới nếu không có)
    - **max_iterations**: Giới hạn số vòng lặp
    """
    agent = get_agent()

    try:
        result = await agent.run(
            query=request.query,
            session_id=request.session_id,
            max_iterations=request.max_iterations,
        )

        return AgentRunResponse(
            session_id=result.session_id,
            run_id=result.run_id,
            query=result.query,
            answer=result.answer,
            status=result.status,
            iterations=result.iterations,
            tools_used=result.tools_used,
            execution_time=result.execution_time,
            total_tokens=result.total_tokens,
        )

    except Exception as e:
        logger.error(f"Lỗi khi chạy agent: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent gặp lỗi: {str(e)}",
        )


@agent_router.get(
    "/stats",
    response_model=AgentStatsResponse,
    summary="Thống kê Agent",
)
async def get_stats() -> AgentStatsResponse:
    """Lấy thống kê hoạt động của agent."""
    agent = get_agent()
    stats = agent.get_stats()
    return AgentStatsResponse(**stats)


@agent_router.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Lịch sử Session",
)
async def get_session(session_id: str) -> SessionHistoryResponse:
    """Lấy lịch sử hội thoại của một session."""
    agent = get_agent()

    memory = agent._sessions.get(session_id)
    if not memory:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' không tồn tại",
        )

    messages = memory.get_conversation()
    return SessionHistoryResponse(
        session_id=session_id,
        message_count=len(messages),
        messages=[
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ],
    )


# ── Tools Endpoints ────────────────────────────────────────

@tools_router.get(
    "",
    response_model=ToolsListResponse,
    summary="Danh sách Tools",
)
async def list_tools() -> ToolsListResponse:
    """Lấy danh sách tất cả tools có sẵn."""
    agent = get_agent()
    tools = agent._executor.list_tools()
    return ToolsListResponse(
        total=len(tools),
        tools=[ToolInfo(**tool) for tool in tools],
    )


# Exception handlers
def setup_exception_handlers(app: FastAPI) -> None:
    """Đăng ký global exception handlers."""

    @app.exception_handler(404)
    async def not_found_handler(request, exc) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": "Không tìm thấy", "detail": str(exc.detail)},
        )

    @app.exception_handler(500)
    async def server_error_handler(request, exc) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "Lỗi máy chủ nội bộ", "detail": "Vui lòng thử lại sau"},
        )
