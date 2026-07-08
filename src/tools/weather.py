"""
weather.py - Weather Information Tool

Lấy thông tin thời tiết hiện tại và dự báo từ OpenWeatherMap API.
Fallback sang mock data nếu không có API key (cho development/testing).
"""

from __future__ import annotations

from typing import Any

import httpx

from src.tools.base import BaseTool, ToolResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Mapping mã thời tiết sang icon
WEATHER_ICONS = {
    "01": "☀️",   # clear sky
    "02": "⛅",   # few clouds
    "03": "☁️",   # scattered clouds
    "04": "☁️",   # broken clouds
    "09": "🌧️",   # shower rain
    "10": "🌦️",   # rain
    "11": "⛈️",   # thunderstorm
    "13": "❄️",   # snow
    "50": "🌫️",   # mist
}

# Mô tả tiếng Việt cho các condition
WEATHER_DESCRIPTIONS_VI = {
    "clear sky": "Trời quang đãng",
    "few clouds": "Ít mây",
    "scattered clouds": "Mây rải rác",
    "broken clouds": "Nhiều mây",
    "overcast clouds": "U ám",
    "shower rain": "Mưa rào",
    "moderate rain": "Mưa vừa",
    "light rain": "Mưa nhẹ",
    "heavy intensity rain": "Mưa to",
    "thunderstorm": "Giông sét",
    "snow": "Tuyết",
    "mist": "Sương mù",
    "haze": "Khói mù",
    "fog": "Sương mù dày",
}


class WeatherTool(BaseTool):
    """
    Tool lấy thông tin thời tiết hiện tại theo thành phố.
    
    Yêu cầu: OPENWEATHER_API_KEY (có free tier tại openweathermap.org)
    Nếu không có API key: trả về mock data (chỉ cho testing)
    """

    name = "weather"
    description = (
        "Lấy thông tin thời tiết hiện tại và dự báo cho một thành phố. "
        "Dùng khi người dùng hỏi về thời tiết, nhiệt độ, độ ẩm, "
        "gió hoặc các điều kiện thời tiết hiện tại."
    )
    parameters = {
        "city": {
            "type": "string",
            "description": "Tên thành phố (tiếng Anh hoặc tiếng Việt). Ví dụ: 'Hà Nội', 'Ho Chi Minh City', 'Đà Nẵng'",
            "required": True,
        },
        "units": {
            "type": "string",
            "description": "Đơn vị nhiệt độ: 'metric' (°C) hoặc 'imperial' (°F). Mặc định: 'metric'",
            "required": False,
        },
    }

    # Mapping tên thành phố tiếng Việt sang tiếng Anh
    CITY_MAPPING = {
        "hà nội": "Hanoi",
        "hồ chí minh": "Ho Chi Minh City",
        "tp hcm": "Ho Chi Minh City",
        "sài gòn": "Ho Chi Minh City",
        "đà nẵng": "Da Nang",
        "cần thơ": "Can Tho",
        "hải phòng": "Hai Phong",
        "huế": "Hue",
        "nha trang": "Nha Trang",
        "đà lạt": "Da Lat",
        "vũng tàu": "Vung Tau",
        "quy nhơn": "Quy Nhon",
        "vinh": "Vinh",
        "buôn ma thuột": "Buon Ma Thuot",
    }

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key
        self._base_url = "https://api.openweathermap.org/data/2.5"

    async def execute(
        self,
        city: str = "",
        units: str = "metric",
        **kwargs: Any,
    ) -> ToolResult:
        """Lấy thông tin thời tiết."""
        if not city:
            return self.error_result("Thiếu tên thành phố")

        # Map tên thành phố
        city_query = self.CITY_MAPPING.get(city.lower(), city)
        logger.tool_call(self.name, {"city": city_query, "units": units})  # type: ignore

        if not self._api_key:
            return await self._mock_weather(city)

        return await self._fetch_weather(city_query, units)

    async def _fetch_weather(self, city: str, units: str) -> ToolResult:
        """Lấy thời tiết từ OpenWeatherMap API."""
        unit_symbol = "°C" if units == "metric" else "°F"
        
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{self._base_url}/weather",
                    params={
                        "q": city,
                        "appid": self._api_key,
                        "units": units,
                        "lang": "vi",
                    },
                )

                if response.status_code == 404:
                    return self.error_result(f"Không tìm thấy thành phố: '{city}'")
                if response.status_code == 401:
                    return self.error_result("API key OpenWeatherMap không hợp lệ")

                response.raise_for_status()
                data = response.json()

            weather = data["weather"][0]
            main = data["main"]
            wind = data.get("wind", {})
            sys = data.get("sys", {})

            # Icon
            icon_code = weather.get("icon", "01d")[:2]
            icon = WEATHER_ICONS.get(icon_code, "🌡️")

            # Dịch mô tả
            description_en = weather.get("description", "")
            description_vi = WEATHER_DESCRIPTIONS_VI.get(description_en, description_en)

            output = {
                "city": data.get("name", city),
                "country": sys.get("country", ""),
                "icon": icon,
                "condition": description_vi,
                "temperature": {
                    "current": round(main.get("temp", 0), 1),
                    "feels_like": round(main.get("feels_like", 0), 1),
                    "min": round(main.get("temp_min", 0), 1),
                    "max": round(main.get("temp_max", 0), 1),
                    "unit": unit_symbol,
                },
                "humidity": f"{main.get('humidity', 0)}%",
                "wind_speed": f"{wind.get('speed', 0)} m/s",
                "visibility": f"{data.get('visibility', 0) / 1000:.1f} km",
                "summary": (
                    f"{icon} {data.get('name', city)}: {description_vi}, "
                    f"{round(main.get('temp', 0), 1)}{unit_symbol}, "
                    f"Độ ẩm {main.get('humidity', 0)}%"
                ),
            }

            logger.tool_result(self.name, output["summary"])  # type: ignore
            return self.success_result(output)

        except httpx.HTTPStatusError as e:
            return self.error_result(f"OpenWeatherMap API lỗi: {e.response.status_code}")
        except Exception as e:
            return self.error_result(f"Lỗi lấy thông tin thời tiết: {e}")

    async def _mock_weather(self, city: str) -> ToolResult:
        """Mock data cho development (khi không có API key)."""
        logger.warning("Không có OPENWEATHER_API_KEY, trả về mock weather data")

        mock_data = {
            "city": city,
            "country": "VN",
            "icon": "⛅",
            "condition": "Mây rải rác (mock data - cần API key thật)",
            "temperature": {
                "current": 32.5,
                "feels_like": 36.0,
                "min": 28.0,
                "max": 35.0,
                "unit": "°C",
            },
            "humidity": "75%",
            "wind_speed": "3.5 m/s",
            "visibility": "10.0 km",
            "summary": f"⛅ {city}: Mây rải rác (mock), 32.5°C, Độ ẩm 75%",
            "note": "⚠️ Đây là dữ liệu giả. Thêm OPENWEATHER_API_KEY vào .env để lấy dữ liệu thật.",
        }

        return self.success_result(mock_data)
