"""Calculate cell-wise derived features from a restricted arithmetic expression."""

import ast

import numpy as np


_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.UAdd: np.positive, ast.USub: np.negative}
_FUNCTIONS = {"abs": np.abs, "sqrt": np.sqrt, "log10": np.log10, "log1p": np.log1p}


def derive_feature(expression, operands, size):
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in operands:
            return operands[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            if len(node.args) == 1 and not node.keywords:
                return _FUNCTIONS[node.func.id](evaluate(node.args[0]))
        raise ValueError("Use selected aliases, numbers, + - * / **, parentheses, abs, sqrt, log10 or log1p.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
        with np.errstate(all="ignore"):
            values = np.broadcast_to(np.asarray(evaluate(tree.body), dtype=float), (size,)).copy()
    except (SyntaxError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid feature expression.") from exc
    values[~np.isfinite(values)] = np.nan
    return values


def range_keep(values, lower, upper, *, exclude_inside=False, exclude_missing=False):
    if lower > upper:
        raise ValueError("Lower bound must be at or below the upper bound.")
    finite = np.isfinite(values)
    inside = (lower <= values) & (values <= upper)
    return np.where(finite, ~inside if exclude_inside else inside, not exclude_missing)
