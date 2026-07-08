"""
calculator.py - Công cụ tính toán toán học

Hỗ trợ:
- Biểu thức số học cơ bản: + - * / ** %
- Hàm toán học: sin, cos, sqrt, log, ...
- Tính toán symbolic với sympy
- Không cần API key
"""

from __future__ import annotations

import ast
import math
import operator as op
from typing import Any

from src.tools.base import BaseTool, ToolResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Các operator được phép
SAFE_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.BitXor: op.xor,
    ast.USub: op.neg,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
}

# Các hàm toán học được phép
SAFE_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
    "inf": math.inf,
}


def _safe_eval(node: ast.AST) -> float | int:
    """Đánh giá biểu thức AST một cách an toàn (không dùng eval())."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Giá trị không hợp lệ: {node.value}")

    elif isinstance(node, ast.BinOp):
        op_func = SAFE_OPERATORS.get(type(node.op))
        if not op_func:
            raise ValueError(f"Phép toán không được hỗ trợ: {type(node.op).__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        # Ngăn division by zero
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Không thể chia cho 0")
        return op_func(left, right)

    elif isinstance(node, ast.UnaryOp):
        op_func = SAFE_OPERATORS.get(type(node.op))
        if not op_func:
            raise ValueError(f"Unary op không được hỗ trợ: {type(node.op).__name__}")
        return op_func(_safe_eval(node.operand))

    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Chỉ gọi hàm đơn giản")
        func_name = node.func.id
        func = SAFE_FUNCTIONS.get(func_name)
        if not func:
            raise ValueError(f"Hàm không được phép: {func_name}")
        args = [_safe_eval(arg) for arg in node.args]
        return func(*args)

    elif isinstance(node, ast.Name):
        value = SAFE_FUNCTIONS.get(node.id)
        if value is None or callable(value):
            raise ValueError(f"Tên không hợp lệ: {node.id}")
        return value  # type: ignore

    else:
        raise ValueError(f"Node type không được hỗ trợ: {type(node).__name__}")


class CalculatorTool(BaseTool):
    """
    Tool tính toán biểu thức toán học an toàn.
    
    Không dùng eval() trực tiếp - parse AST để đảm bảo an toàn.
    Hỗ trợ sympy để tính toán symbolic (nếu cài đặt).
    """

    name = "calculator"
    description = (
        "Tính toán biểu thức toán học. "
        "Hỗ trợ: +, -, *, /, **, %, sqrt(), sin(), cos(), tan(), "
        "log(), exp(), abs(), round(), ceil(), floor(), factorial(). "
        "Dùng khi cần tính toán số học chính xác."
    )
    parameters = {
        "expression": {
            "type": "string",
            "description": "Biểu thức toán học cần tính. Ví dụ: '2 + 3 * 4', 'sqrt(144)', 'sin(pi/2)'",
            "required": True,
        }
    }

    async def execute(self, expression: str = "", **kwargs: Any) -> ToolResult:
        """Tính toán biểu thức và trả về kết quả."""
        if not expression:
            return self.error_result("Thiếu biểu thức cần tính")

        # Làm sạch biểu thức
        expression = expression.strip()
        logger.tool_call(self.name, {"expression": expression})  # type: ignore

        # Thử dùng sympy nếu có
        try:
            return await self._calculate_with_sympy(expression)
        except ImportError:
            pass
        except Exception:
            pass

        # Fallback: dùng safe AST eval
        return await self._calculate_safe(expression)

    async def _calculate_safe(self, expression: str) -> ToolResult:
        """Tính toán bằng AST parsing an toàn."""
        try:
            # Thay thế các ký tự phổ biến
            expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")

            tree = ast.parse(expr, mode="eval")
            result = _safe_eval(tree.body)

            # Format kết quả
            if isinstance(result, float):
                if result == int(result):
                    formatted = str(int(result))
                else:
                    formatted = f"{result:.10g}"
            else:
                formatted = str(result)

            output = {
                "expression": expression,
                "result": result,
                "formatted": formatted,
            }

            logger.tool_result(self.name, formatted)  # type: ignore
            return self.success_result(output)

        except ZeroDivisionError:
            return self.error_result("Lỗi: Chia cho 0")
        except (ValueError, TypeError) as e:
            return self.error_result(f"Biểu thức không hợp lệ: {e}")
        except SyntaxError:
            return self.error_result(f"Cú pháp sai: '{expression}'")

    async def _calculate_with_sympy(self, expression: str) -> ToolResult:
        """Tính toán bằng sympy - hỗ trợ symbolic math."""
        import sympy  # type: ignore

        expr = expression.replace("^", "**")
        result = sympy.sympify(expr)
        evaluated = float(result.evalf())

        output = {
            "expression": expression,
            "symbolic": str(result),
            "result": evaluated,
            "formatted": str(result),
        }
        return self.success_result(output)
