"""
file_manager.py - File Manager Tool (Sandboxed)

Cho phép agent đọc/ghi file trong thư mục sandbox được phép.
Bảo mật: chỉ cho phép truy cập vào thư mục data/ - ngăn path traversal.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool, ToolResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Thư mục được phép truy cập (sandbox)
ALLOWED_BASE_DIR = Path("data")


class FileManagerTool(BaseTool):
    """
    Tool đọc và ghi file trong sandbox directory (data/).
    
    Bảo mật:
    - Chỉ được truy cập trong thư mục data/
    - Không được dùng .. để thoát sandbox
    - Giới hạn kích thước file
    """

    name = "file_manager"
    description = (
        "Đọc hoặc ghi file văn bản trong thư mục data/. "
        "Dùng để lưu kết quả, đọc dữ liệu từ file, hoặc "
        "tạo báo cáo. Chỉ hỗ trợ file văn bản (.txt, .md, .json, .csv)."
    )
    parameters = {
        "operation": {
            "type": "string",
            "description": "Thao tác: 'read' (đọc), 'write' (ghi), 'list' (liệt kê), 'delete' (xóa)",
            "required": True,
        },
        "path": {
            "type": "string",
            "description": "Đường dẫn file (tương đối trong data/). Ví dụ: 'output.txt', 'reports/summary.md'",
            "required": True,
        },
        "content": {
            "type": "string",
            "description": "Nội dung để ghi (chỉ cần cho operation='write')",
            "required": False,
        },
        "encoding": {
            "type": "string",
            "description": "Encoding file (mặc định: 'utf-8')",
            "required": False,
        },
    }

    MAX_FILE_SIZE = 1 * 1024 * 1024  # 1 MB
    ALLOWED_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".yaml", ".yml", ".log"}

    def __init__(self, base_dir: str | Path = "data") -> None:
        self._base_dir = Path(base_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, relative_path: str) -> Path:
        """
        Giải quyết đường dẫn và kiểm tra sandbox security.
        
        Raises:
            PermissionError: Nếu path cố thoát khỏi sandbox
        """
        resolved = (self._base_dir / relative_path).resolve()

        # Kiểm tra không thoát khỏi sandbox
        if not str(resolved).startswith(str(self._base_dir)):
            raise PermissionError(
                f"Truy cập bị từ chối: '{relative_path}' nằm ngoài sandbox"
            )

        # Kiểm tra extension
        if resolved.suffix and resolved.suffix.lower() not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Extension '{resolved.suffix}' không được phép. "
                f"Cho phép: {self.ALLOWED_EXTENSIONS}"
            )

        return resolved

    async def execute(
        self,
        operation: str = "",
        path: str = "",
        content: str = "",
        encoding: str = "utf-8",
        **kwargs: Any,
    ) -> ToolResult:
        """Thực thi file operation."""
        operation = operation.lower().strip()
        logger.tool_call(self.name, {"operation": operation, "path": path})  # type: ignore

        handlers = {
            "read": self._read_file,
            "write": self._write_file,
            "list": self._list_files,
            "delete": self._delete_file,
        }

        handler = handlers.get(operation)
        if not handler:
            return self.error_result(
                f"Operation '{operation}' không hợp lệ. "
                f"Chọn: {list(handlers.keys())}"
            )

        try:
            file_path = self._resolve_path(path) if path else self._base_dir
            return await handler(file_path, content=content, encoding=encoding)
        except PermissionError as e:
            return self.error_result(str(e))
        except ValueError as e:
            return self.error_result(str(e))

    async def _read_file(self, path: Path, **kwargs: Any) -> ToolResult:
        """Đọc nội dung file."""
        encoding = kwargs.get("encoding", "utf-8")

        if not path.exists():
            return self.error_result(f"File không tồn tại: '{path.name}'")

        if not path.is_file():
            return self.error_result(f"'{path.name}' không phải là file")

        if path.stat().st_size > self.MAX_FILE_SIZE:
            return self.error_result(
                f"File quá lớn (>{self.MAX_FILE_SIZE // 1024}KB): '{path.name}'"
            )

        content = path.read_text(encoding=encoding)
        output = {
            "path": str(path.relative_to(self._base_dir)),
            "size": path.stat().st_size,
            "lines": content.count("\n") + 1,
            "content": content,
        }

        logger.tool_result(self.name, f"Đọc file {path.name} ({path.stat().st_size} bytes)")  # type: ignore
        return self.success_result(output)

    async def _write_file(self, path: Path, **kwargs: Any) -> ToolResult:
        """Ghi nội dung vào file."""
        content = kwargs.get("content", "")
        encoding = kwargs.get("encoding", "utf-8")

        if not content:
            return self.error_result("Thiếu nội dung để ghi (content)")

        # Tạo thư mục cha nếu cần
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(content, encoding=encoding)

        output = {
            "path": str(path.relative_to(self._base_dir)),
            "bytes_written": len(content.encode(encoding)),
            "message": f"Đã ghi thành công vào '{path.name}'",
        }

        logger.tool_result(self.name, f"Ghi file {path.name}")  # type: ignore
        return self.success_result(output)

    async def _list_files(self, path: Path, **kwargs: Any) -> ToolResult:
        """Liệt kê files trong thư mục."""
        target = path if path.is_dir() else self._base_dir

        if not target.exists():
            return self.error_result(f"Thư mục không tồn tại: '{target}'")

        files = []
        for item in sorted(target.iterdir()):
            if item.name.startswith("."):
                continue
            files.append(
                {
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else 0,
                    "extension": item.suffix if item.is_file() else "",
                }
            )

        output = {
            "directory": str(target.relative_to(self._base_dir)) or ".",
            "total": len(files),
            "files": files,
        }

        return self.success_result(output)

    async def _delete_file(self, path: Path, **kwargs: Any) -> ToolResult:
        """Xóa file (không xóa được thư mục)."""
        if not path.exists():
            return self.error_result(f"File không tồn tại: '{path.name}'")

        if path.is_dir():
            return self.error_result("Không thể xóa thư mục qua tool này")

        path.unlink()
        return self.success_result({"message": f"Đã xóa file '{path.name}'"})
