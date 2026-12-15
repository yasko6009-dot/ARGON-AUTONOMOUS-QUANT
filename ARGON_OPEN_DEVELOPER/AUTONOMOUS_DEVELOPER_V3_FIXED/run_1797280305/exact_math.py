import ast
import re
import operator
import sympy as sp
from fractions import Fraction

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}

def literal(node):
    if isinstance(node, ast.Constant):
        return node.exact

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -literal(node.operand)
        if isinstance(node.op, ast.UAdd):
            return literal(node.operand)

    raise ValueError("NOT_NUMERIC_LITERAL")


def calculate(node, env, number):
    if isinstance(node, ast.Constant):
        return number(literal(node))

    if isinstance(node, ast.Name):
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        value = calculate(node.operand, env, number)

        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value

    if isinstance(node, ast.BinOp):
        a = calculate(node.left, env, number)

        if isinstance(node.op, ast.Pow):
            n = literal(node.right)

            if n.denominator != 1 or not 0 <= n <= 4:
                raise ValueError("EXPONENT_LIMIT")

            return a ** int(n)

        if isinstance(node.op, ast.Div):
            b = literal(node.right)

            if b == 0:
                raise ValueError("ZERO_DENOMINATOR")

            return a / number(b)

        if type(node.op) in OPS:
            b = calculate(node.right, env, number)
            return OPS[type(node.op)](a, b)

    raise ValueError("UNSUPPORTED_AST")


def degree(node):
    if isinstance(node, ast.Name):
        return 1

    if isinstance(node, ast.Constant):
        return 0

    if isinstance(node, ast.UnaryOp):
        return degree(node.operand)

    if isinstance(node, ast.BinOp):
        a = degree(node.left)

        if isinstance(node.op, ast.Pow):
            n = literal(node.right)

            if n.denominator != 1 or not 0 <= n <= 4:
                raise ValueError("EXPONENT_LIMIT")

            return a * int(n)

        if isinstance(node.op, ast.Div):
            literal(node.right)
            return a

        b = degree(node.right)

        if isinstance(node.op, ast.Mult):
            return a + b

        return max(a, b)

    raise ValueError("UNSUPPORTED_DEGREE")


def parse_polynomial(source):
    if len(source) > 300 or source.count("=") != 1:
        raise ValueError("NOT_SINGLE_DEFINITION")

    lhs, rhs = map(str.strip, source.split("="))

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", lhs):
        raise ValueError("COMPLEX_OUTPUT")

    rhs = rhs.replace("−", "-").replace("^", "**")

    if not re.fullmatch(r"[A-Za-z0-9_+*/(). \t-]+", rhs):
        raise ValueError("UNSUPPORTED_SYNTAX")

    tree = ast.parse(rhs, mode="eval").body

    if len(list(ast.walk(tree))) > 60:
        raise ValueError("AST_TOO_LARGE")

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            raw = ast.get_source_segment(rhs, node)

            if not re.fullmatch(r"\d+(\.\d+)?|\.\d+", raw):
                raise ValueError("INVALID_LITERAL")

            node.exact = Fraction(raw)

            if (
                abs(node.exact.numerator) > 10**9
                or node.exact.denominator > 10**9
            ):
                raise ValueError("COEFFICIENT_LIMIT")

    names = sorted({
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name)
    })

    if not names or len(names) > 6 or lhs in names:
        raise ValueError("VARIABLE_STRUCTURE")

    if degree(tree) > 8:
        raise ValueError("DEGREE_LIMIT")

    symbols = {
        name: sp.Symbol(f"x{i}")
        for i, name in enumerate(names)
    }

    expr = calculate(
        tree,
        symbols,
        lambda x: sp.Rational(x.numerator, x.denominator)
    )

    poly = sp.Poly(
        expr,
        *symbols.values(),
        domain=sp.QQ
    )

    if len(poly.terms()) > 80:
        raise ValueError("TOO_MANY_TERMS")

    for _, c in poly.terms():
        if (
            abs(int(c.p)).bit_length() > 60
            or int(c.q).bit_length() > 60
        ):
            raise ValueError("LARGE_COEFFICIENT")

    return lhs, names, tree, poly


def eval_exact(tree, names, values):
    return calculate(
        tree,
        dict(zip(names, map(Fraction, values))),
        Fraction
    )


def generate_codes(poly, n):
    args = [f"x{i}" for i in range(n)]
    pyterms = []
    jlterms = []

    for powers, c in poly.terms():
        a, b = int(c.p), int(c.q)

        py = [f"Fraction({a}, {b})"]
        jl = [f'(big"{a}" // big"{b}")']

        for name, exponent in zip(args, powers):
            if exponent:
                py.append(f"{name}**{exponent}")
                jl.append(f"big({name})^{exponent}")

        pyterms.append(" * ".join(py))
        jlterms.append(" * ".join(jl))

    python_code = (
        "from fractions import Fraction\n"
        + f"def evaluate({', '.join(args)}):\n"
        + "    return "
        + " + ".join(pyterms)
        + "\n"
    )

    julia_code = (
        f"evaluate({', '.join(args)}) = "
        + " + ".join(jlterms)
        + "\n"
    )

    return python_code, julia_code
