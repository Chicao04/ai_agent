"""
agent_prompts.py - Prompt Templates cho vòng lặp Agent

Chứa các template cho:
- ReAct loop (Reason + Act)
- Planning
- Summarization
- Memory compression
"""

from __future__ import annotations

from datetime import datetime


# ── ReAct Loop Template ────────────────────────────────────

REACT_PROMPT_TEMPLATE = """## Nhiệm vụ
{query}

## Lịch sử hành động (nếu có)
{action_history}

## Kết quả quan sát gần nhất
{last_observation}

## Hướng dẫn
Dựa vào thông tin trên, hãy quyết định bước tiếp theo.
Nhớ trả lời bằng JSON hợp lệ theo định dạng đã chỉ định.

Nếu đã có đủ thông tin, hãy đưa ra "final_answer".
Nếu cần thêm thông tin, hãy gọi tool phù hợp.
"""

# ── Planning Template ──────────────────────────────────────

PLANNING_PROMPT_TEMPLATE = """## Yêu cầu cần lập kế hoạch
{query}

## Các công cụ có sẵn
{tools_description}

## Thông tin bổ sung
{context}

Hãy tạo một kế hoạch chi tiết để giải quyết yêu cầu trên.
Trả lời bằng JSON hợp lệ theo định dạng đã chỉ định.
"""

# ── Summarize Template ─────────────────────────────────────

SUMMARIZE_PROMPT_TEMPLATE = """## Nội dung cần tóm tắt
{content}

## Mục đích tóm tắt
{purpose}

Hãy tóm tắt nội dung trên một cách súc tích và chính xác.
Tập trung vào: {focus_points}
"""

# ── Memory Compression Template ────────────────────────────

MEMORY_COMPRESSION_TEMPLATE = """## Lịch sử hội thoại dài cần nén lại
{conversation_history}

Hãy nén lịch sử hội thoại này thành một bản tóm tắt ngắn gọn,
giữ lại các thông tin quan trọng nhất để agent có thể tiếp tục công việc.

Tóm tắt nên bao gồm:
1. Mục tiêu ban đầu của người dùng
2. Những gì đã được tìm hiểu/thực hiện
3. Kết quả quan trọng đã thu được
4. Bước tiếp theo cần làm (nếu có)

Giới hạn: {max_words} từ.
"""

# ── Tool Description Template ──────────────────────────────

TOOL_DESCRIPTION_TEMPLATE = """{tool_name}:
  Mô tả: {description}
  Tham số đầu vào:
{parameters}
  Ví dụ:
{example}
"""

# ── Error Recovery Template ────────────────────────────────

ERROR_RECOVERY_TEMPLATE = """## Lỗi đã xảy ra
Tool: {tool_name}
Input: {tool_input}
Lỗi: {error_message}

## Nhiệm vụ gốc
{original_query}

## Lịch sử hành động trước đó
{action_history}

Lỗi đã xảy ra khi gọi tool '{tool_name}'.
Hãy phân tích lỗi và quyết định:
1. Thử lại với input khác
2. Dùng tool khác thay thế
3. Trả lời trực tiếp dựa trên thông tin đã có
4. Thông báo không thể hoàn thành nhiệm vụ

Trả lời bằng JSON hợp lệ.
"""


# ── Format Functions ───────────────────────────────────────

def format_react_prompt(
    query: str,
    action_history: list[dict] | None = None,
    last_observation: str = "",
) -> str:
    """
    Format ReAct prompt với lịch sử hành động.
    
    Args:
        query: Câu hỏi/nhiệm vụ gốc của người dùng
        action_history: Danh sách các hành động đã thực hiện
        last_observation: Kết quả quan sát từ lần gọi tool cuối
        
    Returns:
        Prompt string đã được format
    """
    if not action_history:
        history_str = "Chưa có hành động nào."
    else:
        lines = []
        for i, action in enumerate(action_history, 1):
            thought = action.get("thought", "")
            act = action.get("action", "")
            act_input = action.get("action_input", {})
            obs = action.get("observation", "")
            lines.append(
                f"[Bước {i}]\n"
                f"  Suy nghĩ: {thought}\n"
                f"  Hành động: {act}\n"
                f"  Input: {act_input}\n"
                f"  Kết quả: {obs}\n"
            )
        history_str = "\n".join(lines)

    return REACT_PROMPT_TEMPLATE.format(
        query=query,
        action_history=history_str,
        last_observation=last_observation or "Chưa có quan sát nào.",
    )


def format_planning_prompt(
    query: str,
    tools_description: str,
    context: str = "",
) -> str:
    """
    Format planning prompt.
    
    Args:
        query: Nhiệm vụ cần lập kế hoạch
        tools_description: Mô tả các tools có sẵn
        context: Thông tin context bổ sung
        
    Returns:
        Prompt string đã được format
    """
    return PLANNING_PROMPT_TEMPLATE.format(
        query=query,
        tools_description=tools_description,
        context=context or "Không có thông tin bổ sung.",
    )


def format_tool_descriptions(tools: list[dict]) -> str:
    """
    Format danh sách tools thành string mô tả dễ đọc cho LLM.
    
    Args:
        tools: List of tool info dicts với keys: name, description, parameters, example
        
    Returns:
        Formatted string mô tả tất cả tools
    """
    lines = []
    for i, tool in enumerate(tools, 1):
        name = tool.get("name", "")
        desc = tool.get("description", "")
        params = tool.get("parameters", {})
        example = tool.get("example", "")

        # Format parameters
        param_lines = []
        for param_name, param_info in params.items():
            required = "bắt buộc" if param_info.get("required") else "tùy chọn"
            param_lines.append(
                f"    - {param_name} ({param_info.get('type', 'string')}, {required}): "
                f"{param_info.get('description', '')}"
            )
        params_str = "\n".join(param_lines) or "    Không có tham số"

        lines.append(f"{i}. **{name}**: {desc}")
        lines.append(f"   Tham số:\n{params_str}")
        if example:
            lines.append(f"   Ví dụ: {example}")
        lines.append("")

    return "\n".join(lines)


def build_current_datetime() -> str:
    """Trả về datetime hiện tại dạng string đẹp."""
    now = datetime.now()
    weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    weekday = weekdays[now.weekday()]
    return f"{weekday}, {now.strftime('%d/%m/%Y %H:%M:%S')}"
