"""
test_api.py - Integration tests cho FastAPI endpoints

Sử dụng httpx TestClient với mock agent để test API layer.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.routes import create_app
from src.agent.agent import AgentRunResult


# ── Fixtures ───────────────────────────────────────────────

@pytest.fixture
def mock_agent():
    """Mock Agent cho testing."""
    agent = MagicMock()
    
    # Mock run method
    agent.run = AsyncMock(return_value=AgentRunResult(
        session_id="test-session-001",
        run_id="run_test_001",
        query="Test query",
        answer="Test answer từ agent",
        status="completed",
        iterations=3,
        tools_used=["calculator"],
        execution_time=1.5,
        total_tokens=200,
    ))
    
    # Mock get_stats
    agent.get_stats = MagicMock(return_value={
        "version": "1.0.0",
        "provider": "gemini",
        "model": "gemini-2.0-flash",
        "tools": ["calculator", "search", "weather", "file_manager"],
        "active_sessions": 0,
        "llm_stats": {"total_calls": 0, "total_tokens": 0},
    })
    
    # Mock _executor
    agent._executor = MagicMock()
    agent._executor.list_tools = MagicMock(return_value=[
        {
            "name": "calculator",
            "description": "Tính toán",
            "parameters": {"expression": {"type": "string", "required": True}},
        }
    ])
    
    agent._sessions = {}
    
    return agent


@pytest.fixture
def client(mock_agent):
    """Test client với mock agent."""
    app = create_app()
    
    # Inject mock agent
    import src.api.routes as routes_module
    routes_module._agent = mock_agent
    
    with TestClient(app) as c:
        yield c
    
    # Reset
    routes_module._agent = None


# ── Health Tests ───────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_check_returns_200(self, client: TestClient) -> None:
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client: TestClient) -> None:
        response = client.get("/api/v1/health")
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "provider" in data
        assert data["status"] == "healthy"

    def test_root_endpoint(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data


# ── Agent Run Tests ────────────────────────────────────────

class TestAgentRunEndpoint:

    def test_run_agent_success(self, client: TestClient) -> None:
        """Test chạy agent thành công."""
        payload = {"query": "Tính 2 + 2"}
        response = client.post("/api/v1/agent/run", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Test answer từ agent"
        assert data["status"] == "completed"
        assert data["iterations"] == 3

    def test_run_agent_response_structure(self, client: TestClient) -> None:
        """Test cấu trúc response đầy đủ."""
        payload = {"query": "Hello"}
        response = client.post("/api/v1/agent/run", json=payload)
        data = response.json()
        
        required_fields = [
            "session_id", "run_id", "query", "answer", 
            "status", "iterations", "tools_used",
            "execution_time", "total_tokens", "timestamp"
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_run_agent_with_session_id(self, client: TestClient) -> None:
        """Test chạy với session_id có sẵn."""
        payload = {
            "query": "Tiếp tục",
            "session_id": "existing-session-123",
        }
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 200

    def test_run_agent_empty_query_returns_422(self, client: TestClient) -> None:
        """Test query rỗng trả về 422."""
        payload = {"query": ""}
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 422

    def test_run_agent_missing_query_returns_422(self, client: TestClient) -> None:
        """Test thiếu query trả về 422."""
        payload = {}
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 422

    def test_run_agent_max_iterations_validation(self, client: TestClient) -> None:
        """Test validation max_iterations."""
        # Over limit
        payload = {"query": "test", "max_iterations": 100}
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 422

        # Valid
        payload = {"query": "test", "max_iterations": 10}
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 200

    def test_run_agent_query_too_long_returns_422(self, client: TestClient) -> None:
        """Test query quá dài trả về 422."""
        payload = {"query": "x" * 6000}
        response = client.post("/api/v1/agent/run", json=payload)
        assert response.status_code == 422


# ── Stats Tests ────────────────────────────────────────────

class TestAgentStatsEndpoint:

    def test_get_stats_returns_200(self, client: TestClient) -> None:
        response = client.get("/api/v1/agent/stats")
        assert response.status_code == 200

    def test_stats_response_structure(self, client: TestClient) -> None:
        response = client.get("/api/v1/agent/stats")
        data = response.json()
        assert "version" in data
        assert "provider" in data
        assert "tools" in data
        assert isinstance(data["tools"], list)


# ── Tools Tests ────────────────────────────────────────────

class TestToolsEndpoint:

    def test_list_tools_returns_200(self, client: TestClient) -> None:
        response = client.get("/api/v1/tools")
        assert response.status_code == 200

    def test_list_tools_response_structure(self, client: TestClient) -> None:
        response = client.get("/api/v1/tools")
        data = response.json()
        assert "total" in data
        assert "tools" in data
        assert isinstance(data["tools"], list)

    def test_tools_have_required_fields(self, client: TestClient) -> None:
        response = client.get("/api/v1/tools")
        tools = response.json()["tools"]
        
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "parameters" in tool


# ── Session Tests ──────────────────────────────────────────

class TestSessionEndpoint:

    def test_get_nonexistent_session_returns_404(self, client: TestClient) -> None:
        response = client.get("/api/v1/agent/sessions/nonexistent-id")
        assert response.status_code == 404
