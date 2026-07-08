# 🤖 AI Agent Project

> Một AI Agent thông minh, có khả năng suy luận và sử dụng công cụ để giải quyết các nhiệm vụ phức tạp.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Cài đặt](#cài-đặt)
- [Cấu hình](#cấu-hình)
- [Sử dụng](#sử-dụng)
- [API Reference](#api-reference)
- [Kiểm thử](#kiểm-thử)
- [Cấu trúc dự án](#cấu-trúc-dự-án)

---

## 🎯 Tổng quan

AI Agent này được xây dựng theo kiến trúc **ReAct (Reasoning + Acting)** — agent sẽ lần lượt:

1. **Suy luận (Reason)**: Phân tích yêu cầu, lập kế hoạch hành động
2. **Hành động (Act)**: Gọi các công cụ (tools) để thu thập thông tin
3. **Quan sát (Observe)**: Xem kết quả từ tools
4. **Lặp lại** cho đến khi hoàn thành nhiệm vụ

### Các công cụ (Tools) hiện có

| Công cụ | Mô tả |
|---------|-------|
| 🔍 Search | Tìm kiếm thông tin trên internet |
| 🧮 Calculator | Tính toán biểu thức toán học |
| 🌤️ Weather | Lấy thông tin thời tiết |
| 📁 File Manager | Đọc/ghi file trong sandbox |

---

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│                        User / API                            │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                       Agent Core                             │
│  ┌──────────┐  ┌───────────┐  ┌────────┐  ┌─────────────┐  │
│  │  Planner │  │  Executor │  │ State  │  │   Memory    │  │
│  └──────────┘  └───────────┘  └────────┘  └─────────────┘  │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                         Tools                                │
│   [Search]  [Calculator]  [Weather]  [File Manager]          │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                       LLM Models                             │
│           [Gemini]  [OpenAI]  [Claude]  [Local]              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Cài đặt

### Yêu cầu hệ thống

- Python 3.10 hoặc cao hơn
- pip hoặc uv

### Cài đặt nhanh

```bash
# Clone dự án
git clone https://github.com/your-org/ai-agent-project.git
cd ai-agent-project

# Tạo môi trường ảo
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### Sử dụng Docker

```bash
docker-compose up -d
```

---

## ⚙️ Cấu hình

1. Copy file `.env.example` thành `.env`:

```bash
cp .env.example .env
```

2. Điền các API keys vào file `.env`:

```env
# LLM Provider (chọn một trong các loại sau)
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Default provider
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.0-flash

# Search API
SERPER_API_KEY=your_serper_api_key_here

# Weather API
OPENWEATHER_API_KEY=your_weather_api_key_here

# API Server
API_HOST=0.0.0.0
API_PORT=8000
```

---

## 📖 Sử dụng

### CLI Mode

```bash
# Chạy agent một lần (single query)
python main.py run --query "Thời tiết ở Hà Nội hôm nay thế nào?"

# Chạy interactive mode
python main.py chat

# Xem danh sách tools có sẵn
python main.py tools

# Xem version
python main.py --version
```

### API Server Mode

```bash
# Khởi động API server
python main.py api

# Truy cập Swagger docs
# http://localhost:8000/docs
```

### Python SDK Mode

```python
from src.agent import Agent
from src.utils.config import Config

config = Config()
agent = Agent(config=config)

# Chạy một nhiệm vụ
result = await agent.run("Tính 25 * 48 + 150 / 3")
print(result.answer)
```

---

## 🔌 API Reference

### POST `/api/v1/agent/run`

Chạy agent với một query.

**Request Body:**
```json
{
  "query": "Thời tiết ở Hà Nội hôm nay?",
  "max_iterations": 10,
  "tools": ["weather", "search"],
  "session_id": "optional-session-id"
}
```

**Response:**
```json
{
  "session_id": "abc123",
  "query": "Thời tiết ở Hà Nội hôm nay?",
  "answer": "Thời tiết Hà Nội hôm nay...",
  "iterations": 3,
  "tools_used": ["weather"],
  "execution_time": 2.5,
  "status": "completed"
}
```

### GET `/api/v1/agent/sessions/{session_id}`

Lấy lịch sử của một session.

### GET `/api/v1/tools`

Lấy danh sách tất cả tools có sẵn.

### GET `/api/v1/health`

Kiểm tra trạng thái của server.

---

## 🧪 Kiểm thử

```bash
# Chạy toàn bộ tests
pytest tests/ -v

# Chạy test của một module cụ thể
pytest tests/test_tools.py -v
pytest tests/test_agent.py -v
pytest tests/test_api.py -v

# Chạy với coverage report
pytest tests/ --cov=src --cov-report=html
```

---

## 📁 Cấu trúc dự án

```
ai-agent-project/
├── README.md               # Tài liệu dự án
├── requirements.txt        # Python dependencies
├── .env.example            # Mẫu biến môi trường
├── .gitignore              # Git ignore rules
├── docker-compose.yml      # Docker configuration
├── main.py                 # Điểm khởi động
│
└── src/
    ├── agent/              # 🧠 AI Agent core
    │   ├── agent.py        # Agent loop chính
    │   ├── executor.py     # Thực thi tools
    │   ├── state.py        # Quản lý trạng thái
    │   ├── memory.py       # Bộ nhớ ngắn/dài hạn
    │   └── planner.py      # Lập kế hoạch
    │
    ├── tools/              # 🛠️ Công cụ của Agent
    │   ├── base.py         # Abstract base tool
    │   ├── search.py       # Tìm kiếm web
    │   ├── calculator.py   # Tính toán
    │   ├── weather.py      # Thông tin thời tiết
    │   └── file_manager.py # Quản lý file
    │
    ├── models/             # 🤖 Quản lý LLM
    │   ├── llm_client.py   # LLM client
    │   └── embeddings.py   # Embedding models
    │
    ├── prompts/            # 📝 Prompt templates
    │   ├── system_prompts.py
    │   └── agent_prompts.py
    │
    ├── utils/              # 🔧 Tiện ích
    │   ├── config.py       # Nạp cấu hình
    │   ├── logger.py       # Logging
    │   └── helpers.py      # Hàm tiện ích
    │
    └── api/                # 🌐 REST API
        ├── routes.py       # API endpoints
        └── schemas.py      # Pydantic schemas
```

---

## 📄 License

MIT License - xem file [LICENSE](LICENSE) để biết thêm chi tiết.
