"""
search.py - Web Search Tool

Hỗ trợ hai backend:
1. DuckDuckGo (MIỄN PHÍ, không cần API key) - default
2. Serper.dev (Google Search API, cần API key) - chính xác hơn

Tự động fallback sang DuckDuckGo nếu không có Serper API key.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from src.tools.base import BaseTool, ToolResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SearchTool(BaseTool):
    """
    Tool tìm kiếm thông tin trên internet.
    
    - Không có API key: dùng DuckDuckGo (miễn phí)
    - Có SERPER_API_KEY: dùng Google Search qua Serper.dev
    """

    name = "search"
    description = (
        "Tìm kiếm thông tin trên internet. "
        "Dùng khi cần thông tin mới nhất, thông tin thực tế, "
        "tin tức, giá cả, sự kiện hiện tại hoặc bất kỳ thông tin "
        "nào mà bạn không chắc chắn."
    )
    parameters = {
        "query": {
            "type": "string",
            "description": "Câu truy vấn tìm kiếm. Viết rõ ràng và cụ thể.",
            "required": True,
        },
        "num_results": {
            "type": "integer",
            "description": "Số kết quả muốn lấy (mặc định: 5, tối đa: 10)",
            "required": False,
        },
        "language": {
            "type": "string",
            "description": "Ngôn ngữ tìm kiếm (mặc định: 'vi' cho tiếng Việt)",
            "required": False,
        },
    }

    def __init__(self, serper_api_key: str = "") -> None:
        self._serper_api_key = serper_api_key
        self._use_serper = bool(serper_api_key)

    async def execute(
        self,
        query: str = "",
        num_results: int = 5,
        language: str = "vi",
        **kwargs: Any,
    ) -> ToolResult:
        """Thực hiện tìm kiếm."""
        if not query:
            return self.error_result("Thiếu câu truy vấn tìm kiếm")

        num_results = min(max(1, num_results), 10)
        logger.tool_call(self.name, {"query": query, "num_results": num_results})  # type: ignore

        if self._use_serper:
            return await self._search_serper(query, num_results)
        else:
            return await self._search_duckduckgo(query, num_results)

    async def _search_serper(self, query: str, num_results: int) -> ToolResult:
        """Tìm kiếm qua Serper.dev (Google Search)."""
        url = "https://google.serper.dev/search"
        headers = {
            "X-API-KEY": self._serper_api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": num_results, "hl": "vi"}

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()

            results = []
            for item in data.get("organic", [])[:num_results]:
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("link", ""),
                        "snippet": item.get("snippet", ""),
                        "position": item.get("position", 0),
                    }
                )

            # Thêm answer box nếu có
            answer_box = data.get("answerBox", {})
            if answer_box:
                results.insert(
                    0,
                    {
                        "title": "Answer Box",
                        "url": answer_box.get("link", ""),
                        "snippet": answer_box.get("answer", answer_box.get("snippet", "")),
                        "position": 0,
                    },
                )

            output = {
                "query": query,
                "source": "serper",
                "total_results": len(results),
                "results": results,
            }

            logger.tool_result(self.name, f"{len(results)} kết quả từ Serper")  # type: ignore
            return self.success_result(output)

        except httpx.HTTPStatusError as e:
            return self.error_result(f"Serper API lỗi HTTP {e.response.status_code}: {e}")
        except Exception as e:
            logger.warning(f"Serper lỗi, fallback sang DuckDuckGo: {e}")
            return await self._search_duckduckgo(query, num_results)

    async def _search_duckduckgo(self, query: str, num_results: int) -> ToolResult:
        """Tìm kiếm qua DuckDuckGo (miễn phí)."""
        try:
            from duckduckgo_search import DDGS  # type: ignore

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=num_results):
                    results.append(
                        {
                            "title": r.get("title", ""),
                            "url": r.get("href", ""),
                            "snippet": r.get("body", ""),
                        }
                    )

            output = {
                "query": query,
                "source": "duckduckgo",
                "total_results": len(results),
                "results": results,
            }

            logger.tool_result(self.name, f"{len(results)} kết quả từ DuckDuckGo")  # type: ignore
            return self.success_result(output)

        except ImportError:
            return self.error_result(
                "Cần cài duckduckgo-search: pip install duckduckgo-search"
            )
        except Exception as e:
            return self.error_result(f"Lỗi tìm kiếm DuckDuckGo: {e}")
