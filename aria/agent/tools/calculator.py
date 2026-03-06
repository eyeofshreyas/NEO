"""
aria/agent/tools/calculator.py
Safe math/calculator tool — uses Python's ast module to evaluate expressions
without calling eval() on arbitrary code.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

from .base import Tool, ToolResult

# Allowed operators
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Allowed math functions
_SAFE_FUNCTIONS = {
    name: getattr(math, name)
    for name in [
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "log", "log2", "log10", "exp", "ceil", "floor", "factorial",
        "gcd", "degrees", "radians", "pi", "e", "inf",
    ]
    if hasattr(math, name)
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    elif isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[node.id]  # type: ignore[return-value]
        raise ValueError(f"Unknown name: {node.id!r}")
    elif isinstance(node, ast.BinOp):
        op_fn = _OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op_fn(_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        op_fn = _OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_safe_eval(node.operand))  # type: ignore[call-arg]
    elif isinstance(node, ast.Call):
        fn = _safe_eval(node.func)
        if not callable(fn):
            raise ValueError(f"Not callable: {node.func}")
        args = [_safe_eval(a) for a in node.args]
        return fn(*args)  # type: ignore[return-value]
    elif isinstance(node, ast.Attribute):
        obj = _safe_eval(node.value)
        raise ValueError("Attribute access is not allowed")
    else:
        raise ValueError(f"Unsupported expression type: {type(node).__name__}")


class CalculatorTool(Tool):
    """Evaluate a mathematical expression safely."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluate a mathematical expression. Supports +, -, *, /, **, %, "
            "and math functions like sqrt(), sin(), cos(), log(), etc."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The math expression to evaluate, e.g. '2 ** 10 + sqrt(144)'",
                }
            },
            "required": ["expression"],
        }

    def execute(self, args: dict[str, Any]) -> ToolResult:
        expr = str(args.get("expression", "")).strip()
        if not expr:
            return ToolResult.error("expression is required")
        # Replace ^ with ** for convenience
        expr = expr.replace("^", "**")
        try:
            tree = ast.parse(expr, mode="eval")
            result = _safe_eval(tree)
            # Format nicely: integer if no fractional part
            if isinstance(result, float) and result.is_integer():
                formatted = str(int(result))
            else:
                formatted = f"{result:.10g}"
            return ToolResult.ok(f"{expr} = {formatted}")
        except ZeroDivisionError:
            return ToolResult.error("Division by zero")
        except Exception as exc:
            return ToolResult.error(f"Could not evaluate expression: {exc}")
