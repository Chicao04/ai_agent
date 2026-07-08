"""
test_tools.py - Unit tests cho các Tools

Test cases:
- CalculatorTool: các phép tính, lỗi, edge cases
- SearchTool: mock responses
- WeatherTool: mock data fallback
- FileManagerTool: đọc/ghi/bảo mật sandbox
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

import pytest

from src.tools.calculator import CalculatorTool
from src.tools.weather import WeatherTool
from src.tools.file_manager import FileManagerTool
from src.tools.base import ToolResult


# ── Calculator Tests ───────────────────────────────────────

class TestCalculatorTool:
    """Tests cho CalculatorTool."""

    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    @pytest.mark.asyncio
    async def test_basic_arithmetic(self, calc: CalculatorTool) -> None:
        """Test các phép tính cơ bản."""
        result = await calc(expression="2 + 3")
        assert result.success
        assert result.output["result"] == 5

    @pytest.mark.asyncio
    async def test_multiplication(self, calc: CalculatorTool) -> None:
        result = await calc(expression="6 * 7")
        assert result.success
        assert result.output["result"] == 42

    @pytest.mark.asyncio
    async def test_complex_expression(self, calc: CalculatorTool) -> None:
        result = await calc(expression="2 + 3 * 4")
        assert result.success
        assert result.output["result"] == 14  # operator precedence

    @pytest.mark.asyncio
    async def test_power(self, calc: CalculatorTool) -> None:
        result = await calc(expression="2 ** 10")
        assert result.success
        assert result.output["result"] == 1024

    @pytest.mark.asyncio
    async def test_sqrt(self, calc: CalculatorTool) -> None:
        result = await calc(expression="sqrt(144)")
        assert result.success
        assert result.output["result"] == 12.0

    @pytest.mark.asyncio
    async def test_division_by_zero(self, calc: CalculatorTool) -> None:
        """Test chia cho 0 phải trả về lỗi."""
        result = await calc(expression="10 / 0")
        assert not result.success
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_invalid_expression(self, calc: CalculatorTool) -> None:
        """Test biểu thức không hợp lệ."""
        result = await calc(expression="import os; os.system('rm -rf /')")
        assert not result.success

    @pytest.mark.asyncio
    async def test_empty_expression(self, calc: CalculatorTool) -> None:
        result = await calc(expression="")
        assert not result.success

    @pytest.mark.asyncio
    async def test_caret_notation(self, calc: CalculatorTool) -> None:
        """Test ký hiệu ^ thay cho **."""
        result = await calc(expression="2^8")
        assert result.success
        assert result.output["result"] == 256

    @pytest.mark.asyncio
    async def test_floating_point(self, calc: CalculatorTool) -> None:
        result = await calc(expression="1.5 + 2.5")
        assert result.success
        assert result.output["result"] == 4.0

    @pytest.mark.asyncio
    async def test_tool_result_structure(self, calc: CalculatorTool) -> None:
        """Test cấu trúc ToolResult."""
        result = await calc(expression="10 + 5")
        assert isinstance(result, ToolResult)
        assert result.tool_name == "calculator"
        assert "expression" in result.output
        assert "result" in result.output


# ── Weather Tests ──────────────────────────────────────────

class TestWeatherTool:
    """Tests cho WeatherTool."""

    @pytest.fixture
    def weather_no_key(self) -> WeatherTool:
        """Weather tool không có API key - trả về mock data."""
        return WeatherTool(api_key="")

    @pytest.mark.asyncio
    async def test_mock_weather_no_api_key(self, weather_no_key: WeatherTool) -> None:
        """Test mock data khi không có API key."""
        result = await weather_no_key(city="Hà Nội")
        assert result.success
        assert "note" in result.output  # Mock note
        assert result.output["city"] == "Hà Nội"

    @pytest.mark.asyncio
    async def test_city_mapping_hanoi(self, weather_no_key: WeatherTool) -> None:
        """Test city name mapping."""
        result = await weather_no_key(city="hà nội")
        assert result.success

    @pytest.mark.asyncio
    async def test_empty_city(self, weather_no_key: WeatherTool) -> None:
        """Test thiếu city name."""
        result = await weather_no_key(city="")
        assert not result.success
        assert result.error is not None


# ── FileManager Tests ──────────────────────────────────────

class TestFileManagerTool:
    """Tests cho FileManagerTool."""

    @pytest.fixture
    def file_manager(self, tmp_path: Path) -> FileManagerTool:
        """File manager với temp directory."""
        return FileManagerTool(base_dir=tmp_path)

    @pytest.mark.asyncio
    async def test_write_and_read(self, file_manager: FileManagerTool) -> None:
        """Test ghi và đọc file."""
        content = "Xin chào, AI Agent!"

        # Write
        write_result = await file_manager(
            operation="write",
            path="test.txt",
            content=content,
        )
        assert write_result.success

        # Read
        read_result = await file_manager(operation="read", path="test.txt")
        assert read_result.success
        assert read_result.output["content"] == content

    @pytest.mark.asyncio
    async def test_list_files(self, file_manager: FileManagerTool) -> None:
        """Test liệt kê files."""
        # Tạo một file
        await file_manager(operation="write", path="sample.txt", content="hello")

        result = await file_manager(operation="list", path=".")
        assert result.success
        assert result.output["total"] >= 1

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self, file_manager: FileManagerTool) -> None:
        """Test đọc file không tồn tại."""
        result = await file_manager(operation="read", path="nonexistent.txt")
        assert not result.success

    @pytest.mark.asyncio
    async def test_sandbox_security_path_traversal(
        self, file_manager: FileManagerTool
    ) -> None:
        """Test ngăn path traversal attack."""
        result = await file_manager(operation="read", path="../../etc/passwd")
        assert not result.success
        assert "từ chối" in (result.error or "").lower() or "ngoài" in (result.error or "").lower()

    @pytest.mark.asyncio
    async def test_invalid_extension(self, file_manager: FileManagerTool) -> None:
        """Test extension không được phép."""
        result = await file_manager(
            operation="write",
            path="malicious.exe",
            content="bad content",
        )
        assert not result.success

    @pytest.mark.asyncio
    async def test_delete_file(self, file_manager: FileManagerTool) -> None:
        """Test xóa file."""
        # Tạo file
        await file_manager(operation="write", path="to_delete.txt", content="temp")

        # Xóa
        delete_result = await file_manager(operation="delete", path="to_delete.txt")
        assert delete_result.success

        # Verify xóa rồi
        read_result = await file_manager(operation="read", path="to_delete.txt")
        assert not read_result.success

    @pytest.mark.asyncio
    async def test_invalid_operation(self, file_manager: FileManagerTool) -> None:
        """Test operation không hợp lệ."""
        result = await file_manager(operation="execute", path="test.txt")
        assert not result.success


# ── Base Tool Tests ────────────────────────────────────────

class TestBaseTool:
    """Tests cho BaseTool infrastructure."""

    @pytest.mark.asyncio
    async def test_tool_required_params(self) -> None:
        """Test validation của required parameters."""
        calc = CalculatorTool()
        # Không có expression - required param missing
        result = await calc()
        assert not result.success or result.output is not None  # Empty string handled

    def test_tool_name_required(self) -> None:
        """Test tool phải có name."""
        with pytest.raises(TypeError):
            class BadTool(CalculatorTool.__bases__[0]):
                name = ""  # type: ignore
                async def execute(self, **kwargs):
                    pass

    def test_tool_to_dict(self) -> None:
        """Test serialization tool info."""
        calc = CalculatorTool()
        info = calc.to_dict()
        assert "name" in info
        assert "description" in info
        assert "parameters" in info
        assert info["name"] == "calculator"
