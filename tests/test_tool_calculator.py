from schemas import CalculatorArgs
from tools.calculator import run_calculator


def test_calculator_evaluates_safe_expression() -> None:
    result = run_calculator(CalculatorArgs(expression="2 + 3 * (4 - 1) ** 2"))

    assert result.ok
    assert result.tool == "calculator"
    assert result.data == {"expression": "2 + 3 * (4 - 1) ** 2", "result": 29.0}


def test_calculator_rejects_dangerous_ast_expression() -> None:
    result = run_calculator(CalculatorArgs(expression="__import__('os').system('whoami')"))

    assert not result.ok
    assert result.error is not None
    assert "not allowed" in result.error


def test_calculator_handles_division_by_zero() -> None:
    result = run_calculator(CalculatorArgs(expression="1 / 0"))

    assert not result.ok
    assert result.error == "division by zero"
