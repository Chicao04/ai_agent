"""
tools/base.py - Abstract Base Tool

Mọi tool đều phải kế thừa từ BaseTool và implement:
- name: Tên định danh của tool
- description: Mô tả cho LLM hiểu khi nào dùng
- parameters: Schema tham số đầu vào
- execute(): Logic thực thi
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ── Tool Result Data Class ─────────────────────────────────

@dataclass
class ToolResult:
    """Kết quả trả về từ một tool execution."""
    
    tool_name: str
    success: bool
    output: Any
    error: str | None = None
    execution_time: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return not self.success

    def to_string(self) -> str:
        """Convert kết quả sang chuỗi để đưa vào context của agent."""
        if self.is_error:
            return f"[LỖI từ tool '{self.tool_name}']: {self.error}"
        
        output = self.output
        if isinstance(output, dict):
            import json
            return json.dumps(output, ensure_ascii=False, indent=2)
        if isinstance(output, list):
            return "\n".join(str(item) for item in output)
        return str(output)


# ── Abstract Base Tool ─────────────────────────────────────

class BaseTool(ABC):
    """
    Abstract base class cho tất cả tools của AI Agent.
    
    Cách tạo tool mới:
    
    ```python
    class MyTool(BaseTool):
        name = "my_tool"
        description = "Mô tả tool cho LLM"
        parameters = {
            "query": {
                "type": "string",
                "description": "Tham số input",
                "required": True,
            }
        }
        
        async def execute(self, **kwargs) -> ToolResult:
            query = kwargs.get("query", "")
            result = do_something(query)
            return self.success_result(result)
    ```
    """

    # Override các thuộc tính này trong subclass
    name: str = ""
    description: str = ""
    parameters: dict[str, dict] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.name:
            raise TypeError(f"Tool '{cls.__name__}' phải có thuộc tính 'name'")

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """
        Logic thực thi chính của tool.
        
        Args:
            **kwargs: Các tham số theo schema 'parameters'
            
        Returns:
            ToolResult với kết quả hoặc thông tin lỗi
        """
        ...

    async def __call__(self, **kwargs: Any) -> ToolResult:
        """Gọi tool với timing và error handling tự động."""
        start = time.time()
        try:
            # Validate required parameters
            self._validate_params(kwargs)
            result = await self.execute(**kwargs)
            result.execution_time = time.time() - start
            return result
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                output=None,
                error=str(e),
                execution_time=time.time() - start,
            )

    def _validate_params(self, kwargs: dict) -> None:
        """Kiểm tra các tham số bắt buộc."""
        for param_name, param_info in self.parameters.items():
            if param_info.get("required", False) and param_name not in kwargs:
                raise ValueError(
                    f"Tool '{self.name}' thiếu tham số bắt buộc: '{param_name}'"
                )

    def success_result(self, output: Any, metadata: dict | None = None) -> ToolResult:
        """Helper để tạo successful ToolResult."""
        return ToolResult(
            tool_name=self.name,
            success=True,
            output=output,
            metadata=metadata or {},
        )

    def error_result(self, error: str, metadata: dict | None = None) -> ToolResult:
        """Helper để tạo error ToolResult."""
        return ToolResult(
            tool_name=self.name,
            success=False,
            output=None,
            error=error,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict:
        """Serialize tool info cho LLM context."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def __repr__(self) -> str:
        return f"<Tool: {self.name}>"
