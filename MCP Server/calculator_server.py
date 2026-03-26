# calculator_server.py
from __future__ import annotations
from fastmcp import FastMCP

mcp = FastMCP("calculator")

def _as_number(x) -> float:
    """Accept ints/floats or numeric strings; raise clean errors otherwise."""
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        return float(x.strip())
    raise TypeError("Expected a number (int/float or numeric string)")


@mcp.tool()
async def add(a: float, b: float) -> float:
    """Return a + b."""
    return _as_number(a) + _as_number(b)


@mcp.tool()
async def subtract(a: float, b: float) -> float:
    """Return a - b."""
    return _as_number(a) - _as_number(b)


@mcp.tool()
async def multiply(a: float, b: float) -> float:
    """Return a * b."""
    return _as_number(a) * _as_number(b)


@mcp.tool()
async def divide(a: float, b: float) -> float:
    """Return a / b. Raises ValueError if b is zero."""
    if _as_number(b) == 0:
        raise ValueError("Division by zero is not allowed")
    return _as_number(a) / _as_number(b)


@mcp.tool()
async def power(base: float, exponent: float) -> float:
    """Return base ** exponent."""
    return _as_number(base) ** _as_number(exponent)


@mcp.tool()
async def modulo(a: float, b: float) -> float:
    """Return a % b."""
    if _as_number(b) == 0:
        raise ValueError("Modulo by zero is not allowed")
    return _as_number(a) % _as_number(b)


if __name__ == "__main__":
    mcp.run()