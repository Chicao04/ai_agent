"""
Tools package - Tất cả công cụ của AI Agent

Tools đăng ký ở đây để Agent có thể tự động discover và sử dụng.
"""

from src.tools.base import BaseTool, ToolResult
from src.tools.calculator import CalculatorTool
from src.tools.search import SearchTool
from src.tools.weather import WeatherTool
from src.tools.file_manager import FileManagerTool

__all__ = [
    "BaseTool",
    "ToolResult",
    "CalculatorTool",
    "SearchTool",
    "WeatherTool",
    "FileManagerTool",
]


def get_default_tools(config=None) -> list[BaseTool]:
    """
    Trả về danh sách tools mặc định được cấu hình từ config.
    
    Args:
        config: Config instance (tùy chọn)
        
    Returns:
        List các tool instances sẵn sàng sử dụng
    """
    tools = []

    # Calculator: Luôn có
    tools.append(CalculatorTool())

    # Search: DuckDuckGo miễn phí, hoặc Serper nếu có API key
    serper_key = ""
    if config and config.serper_api_key:
        serper_key = config.serper_api_key
    tools.append(SearchTool(serper_api_key=serper_key))

    # Weather: Mock data nếu không có API key
    weather_key = ""
    if config and config.openweather_api_key:
        weather_key = config.openweather_api_key
    tools.append(WeatherTool(api_key=weather_key))

    # File Manager: Luôn có (sandbox)
    tools.append(FileManagerTool())

    return tools
