from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp


FEATURES = (
    "imbalance",
    "spread",
    "microprice",
    "ret1",
    "ret3",
    "ret6",
    "ret12",
    "ret24",
    "volatility",
    "coverage",
)
DIRECTIONAL = frozenset(
    {"imbalance", "microprice", "ret1", "ret3", "ret6", "ret12", "ret24"}
)
ARITHMETIC = frozenset({"madd", "msub", "mmul", "mavg", "mneg", "mhalf"})
TOKEN = re.compile(r"#\(|[()]|[^\s()]+")


class InvalidProgram(ValueError):
    pass


@dataclass(frozen=True)
class Program:
    source: str
    body: Any
    sympy_expr: sp.Expr
    features: frozenset[str]

    @property
    def canonical(self) -> str:
        return sp.srepr(sp.expand(self.sympy_expr))

    @property
    def identifier(self) -> str:
        return self.canonical

    def evaluate(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURES):
            raise InvalidProgram("feature matrix must have exactly 10 columns")
        with np.errstate(all="ignore"):
            result = np.asarray(_eval(self.body, values), dtype=np.float64)
        if result.shape != (len(values),) or not np.isfinite(result).all():
            raise InvalidProgram("program emitted non-finite or malformed output")
        return np.clip(result, -10_000.0, 10_000.0)


def _read(tokens: list[str], index: int = 0) -> tuple[Any, int]:
    if index >= len(tokens):
        raise InvalidProgram("unexpected end of program")
    token = tokens[index]
    if token == "#(":
        raise InvalidProgram("lambda-lifted programs are not in the verified DSL")
    if token == "(":
        values = []
        index += 1
        while index < len(tokens) and tokens[index] != ")":
            value, index = _read(tokens, index)
            values.append(value)
        if index >= len(tokens):
            raise InvalidProgram("unbalanced program")
        return values, index + 1
    if token == ")":
        raise InvalidProgram("unexpected closing parenthesis")
    return token, index + 1


def _parse(source: str) -> Any:
    tokens = TOKEN.findall(source)
    if not tokens:
        raise InvalidProgram("empty program")
    tree, end = _read(tokens)
    if end != len(tokens):
        raise InvalidProgram("trailing program tokens")
    if (
        not isinstance(tree, list)
        or len(tree) != 2
        or tree[0] != "lambda"
    ):
        raise InvalidProgram("expected a single-argument DreamCoder lambda")
    return tree[1]


def _sympy(node: Any, found: set[str]) -> sp.Expr:
    if isinstance(node, str):
        if node == "mzero":
            return sp.Integer(0)
        if node in FEATURES:
            found.add(node)
            return sp.Symbol(node, real=True)
        try:
            return sp.Rational(node)
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise InvalidProgram(f"unknown DSL token: {node}") from error
    if not isinstance(node, list) or not node:
        raise InvalidProgram("invalid expression node")
    if len(node) == 2 and node[0] in FEATURES and node[1] == "$0":
        found.add(node[0])
        return sp.Symbol(node[0], real=True)
    if not isinstance(node[0], str) or node[0] not in ARITHMETIC:
        raise InvalidProgram(f"unsupported or unsafe primitive: {node[0]}")
    args = [_sympy(arg, found) for arg in node[1:]]
    arity = 1 if node[0] in {"mneg", "mhalf"} else 2
    if len(args) != arity:
        raise InvalidProgram(f"invalid arity for {node[0]}")
    if node[0] == "madd":
        return args[0] + args[1]
    if node[0] == "msub":
        return args[0] - args[1]
    if node[0] == "mmul":
        return args[0] * args[1] / 100
    if node[0] == "mavg":
        return (args[0] + args[1]) / 2
    if node[0] == "mneg":
        return -args[0]
    return args[0] / 2


def parse_program(source: str) -> Program:
    body = _parse(source)
    used: set[str] = set()
    expression = sp.cancel(_sympy(body, used))
    if not used.intersection(DIRECTIONAL):
        raise InvalidProgram("program has no signed directional input")
    if expression == 0:
        raise InvalidProgram("program simplifies to zero")
    return Program(source, body, expression, frozenset(used))


def from_julia_expression(source: str) -> str | None:
    try:
        tree = ast.parse(source, mode="eval").body
    except SyntaxError:
        return None

    def convert(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            name = node.id
            if name in FEATURES:
                return f"({name} $0)"
            match = re.fullmatch(r"x(\d+)", name)
            if match:
                index = int(match.group(1)) - 1
                if 0 <= index < len(FEATURES):
                    return f"({FEATURES[index]} $0)"
            return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            child = convert(node.operand)
            return f"(mneg {child})" if child else None
        if isinstance(node, ast.BinOp):
            left = convert(node.left)
            right = convert(node.right)
            if isinstance(node.op, ast.Add) and left and right:
                return f"(madd {left} {right})"
            if isinstance(node.op, ast.Sub) and left and right:
                return f"(msub {left} {right})"
            if isinstance(node.op, ast.Mult):
                if isinstance(node.left, ast.Constant) and right:
                    constant, child = node.left.value, right
                elif isinstance(node.right, ast.Constant) and left:
                    constant, child = node.right.value, left
                else:
                    return None
                if constant == 0.5:
                    return f"(mhalf {child})"
                if constant == 2:
                    return f"(madd {child} {child})"
                if constant == -1:
                    return f"(mneg {child})"
            return None
        return None

    expression = convert(tree)
    return f"(lambda {expression})" if expression else None


def _eval(node: Any, matrix: np.ndarray) -> np.ndarray | float:
    if isinstance(node, str):
        if node == "mzero":
            return np.zeros(len(matrix), dtype=np.float64)
        if node in FEATURES:
            return matrix[:, FEATURES.index(node)]
        return float(sp.Rational(node))
    if len(node) == 2 and node[0] in FEATURES and node[1] == "$0":
        return matrix[:, FEATURES.index(node[0])]
    name = node[0]
    args = [_eval(arg, matrix) for arg in node[1:]]
    if name == "madd":
        value = args[0] + args[1]
    elif name == "msub":
        value = args[0] - args[1]
    elif name == "mmul":
        value = args[0] * args[1] / 100.0
    elif name == "mavg":
        value = (args[0] + args[1]) / 2.0
    elif name == "mneg":
        value = -args[0]
    else:
        value = args[0] / 2.0
    return np.clip(value, -10_000.0, 10_000.0)
