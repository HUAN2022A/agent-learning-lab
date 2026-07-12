"""Safe arithmetic calculator tool backed by Python AST validation."""

import ast
import operator
from collections.abc import Callable

from schemas import CalculatorArgs, ToolResult

MAX_EXPRESSION_LENGTH = 200
MAX_ABS_RESULT = 1_000_000_000_000
_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def run_calculator(args: CalculatorArgs) -> ToolResult:
    """Evaluate a constrained arithmetic expression."""
    expression = args.expression.strip()
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return ToolResult(ok=False, tool="calculator", error="expression is too long")

    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree.body)
    except ZeroDivisionError:
        return ToolResult(ok=False, tool="calculator", error="division by zero")
    except (SyntaxError, ValueError) as exc:
        return ToolResult(ok=False, tool="calculator", error=str(exc))

    return ToolResult(ok=True, tool="calculator", data={"expression": expression, "result": value})


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise ValueError("only numeric literals are allowed")
        return float(node.value)

    if isinstance(node, ast.BinOp):
        operator_func = _BINARY_OPERATORS.get(type(node.op))
        if operator_func is None:
            raise ValueError(f"operator {type(node.op).__name__} is not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        value = operator_func(left, right)
        if abs(value) > MAX_ABS_RESULT:
            raise ValueError("result is too large")
        return value

    if isinstance(node, ast.UnaryOp):
        unary_operator_func = _UNARY_OPERATORS.get(type(node.op))
        if unary_operator_func is None:
            raise ValueError(f"operator {type(node.op).__name__} is not allowed")
        return unary_operator_func(_eval_node(node.operand))

    raise ValueError(f"node {type(node).__name__} is not allowed")
