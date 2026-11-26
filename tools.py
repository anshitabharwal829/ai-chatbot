"""A calculator that evaluates arithmetic only (never arbitrary Python)."""
import ast
import math
import operator

from langchain_core.tools import tool

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # Stop huge powers from freezing the app.
        if isinstance(node.op, ast.Pow) and left and abs(right) * math.log10(abs(left) + 1) > 1000:
            raise ValueError("result is too large")
        return _BINARY[type(node.op)](left, right)
    raise ValueError("only numbers and + - * / // % ** are allowed")


def calculator_tool(expression: str) -> str:
    try:
        if len(expression) > 200:
            raise ValueError("expression is too long")
        return str(_evaluate(ast.parse(expression.strip(), mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


@tool
def calculator(expression: str) -> str:
    """Do arithmetic. Input is an expression such as '(12 + 8) * 3'."""
    return calculator_tool(expression)
