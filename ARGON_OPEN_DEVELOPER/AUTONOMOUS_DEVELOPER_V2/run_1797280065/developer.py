import ast
import os
import re
import json
import random
import hashlib
import sqlite3
import subprocess
from pathlib import Path
from functools import lru_cache
from collections import Counter

import sympy as sp
import cvc5
from cvc5 import Kind

ROOT = Path.cwd()
SRC = Path(os.environ["ARGON_SRC"])
QUEUE = Path(os.environ["ARGON_QUEUE"])

rng = random.Random(2026)
counts = Counter()

db = sqlite3.connect(
    (SRC / "state/knowledge.sqlite3").as_uri() + "?mode=ro",
    uri=True
)
db.row_factory = sqlite3.Row
db.execute("PRAGMA query_only=ON")


def normalize(s):
    return " ".join(s.split())


@lru_cache(maxsize=64)
def source_file(doc):
    row = db.execute("""
        SELECT content_sha256
        FROM documents
        WHERE document_id=?
    """, (doc,)).fetchone()

    if row is None:
        return None

    for loc in db.execute("""
        SELECT path FROM locations
        WHERE document_id=?
    """, (doc,)):
        p = Path(loc["path"])

        if not p.is_file():
            continue

        if p.suffix.lower() != ".pdf":
            continue

        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()

        if digest == row["content_sha256"]:
            return str(p)

    return None


@lru_cache(maxsize=128)
def page_text(path, page):
    result = subprocess.run(
        [
            "pdftotext",
            "-f", str(page),
            "-l", str(page),
            "-layout", path, "-"
        ],
        capture_output=True,
        text=True,
        timeout=20
    )

    if result.returncode:
        return ""

    return normalize(result.stdout)


def parse_polynomial(source):
    if len(source) > 300:
        raise ValueError("EXPRESSION_TOO_LONG")

    if source.count("=") != 1:
        raise ValueError("NOT_SINGLE_DEFINITION")

    lhs, rhs = map(str.strip, source.split("="))

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", lhs):
        raise ValueError("COMPLEX_OUTPUT")

    rhs = rhs.replace("−", "-").replace("^", "**")

    if not re.fullmatch(r"[A-Za-z0-9_+*()\- \t]+", rhs):
        raise ValueError("UNSUPPORTED_SYNTAX")

    tree = ast.parse(rhs.strip(), mode="eval").body

    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError("AST_TOO_LARGE")

    names = sorted({
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name)
    })

    if not names or len(names) > 6 or lhs in names:
        raise ValueError("UNSUPPORTED_VARIABLE_STRUCTURE")

    symbols = {
        name: sp.Symbol(f"x{i}")
        for i, name in enumerate(names)
    }

    def convert(node):
        if isinstance(node, ast.Constant):
            if type(node.value) is int and abs(node.value) <= 10000:
                return sp.Integer(node.value)

        if isinstance(node, ast.Name):
            return symbols[node.id]

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -convert(node.operand)
            if isinstance(node.op, ast.UAdd):
                return convert(node.operand)

        if isinstance(node, ast.BinOp):
            a = convert(node.left)
            b = convert(node.right)

            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Pow):
                if b.is_Integer and 0 <= int(b) <= 4:
                    return a ** int(b)

        raise ValueError("UNSUPPORTED_AST_NODE")

    expression = convert(tree)
    poly = sp.Poly(expression, *symbols.values())

    if poly.total_degree() > 8 or len(poly.terms()) > 80:
        raise ValueError("POLYNOMIAL_TOO_COMPLEX")

    return lhs, names, tree, poly



def formal_verify(tree, names, poly):
    if hasattr(cvc5, "TermManager"):
        tm = cvc5.TermManager()
        solver = cvc5.Solver(tm)
    else:
        solver = cvc5.Solver()
        tm = solver

    solver.setLogic("QF_NRA")
    solver.setOption("tlimit-per", "3000")

    real_sort = tm.getRealSort()

    variables = {
        name: tm.mkConst(real_sort, f"x{i}")
        for i, name in enumerate(names)
    }

    def real(n):
        return tm.mkReal(int(n))

    def term(kind, *args):
        return tm.mkTerm(kind, *args)

    def power(a, n):
        n = int(n)

        if not 0 <= n <= 8:
            raise ValueError("UNSUPPORTED_EXPONENT")

        result = real(1)

        for _ in range(n):
            result = term(Kind.MULT, result, a)

        return result

    def translate(node):
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise ValueError("INVALID_CONSTANT")
            return real(node.value)

        if isinstance(node, ast.Name):
            return variables[node.id]

        if isinstance(node, ast.UnaryOp):
            a = translate(node.operand)

            if isinstance(node.op, ast.USub):
                return term(Kind.SUB, real(0), a)

            if isinstance(node.op, ast.UAdd):
                return a

        if isinstance(node, ast.BinOp):
            a = translate(node.left)

            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant):
                    raise ValueError("NON_LITERAL_EXPONENT")
                return power(a, node.right.value)

            b = translate(node.right)

            operators = {
                ast.Add: Kind.ADD,
                ast.Sub: Kind.SUB,
                ast.Mult: Kind.MULT
            }

            return term(operators[type(node.op)], a, b)

        raise ValueError("UNSUPPORTED_FORMAL_NODE")

    original = translate(tree)
    expanded = real(0)

    for powers, coefficient in poly.terms():

        value = real(coefficient)

        for variable, exponent in zip(
            variables.values(), powers
        ):
            value = term(
                Kind.MULT,
                value,
                power(variable, exponent)
            )

        expanded = term(Kind.ADD, expanded, value)

    solver.assertFormula(
        term(
            Kind.NOT,
            term(Kind.EQUAL, original, expanded)
        )
    )

    result = solver.checkSat()

    if result.isUnsat():
        return "EQUIVALENT"

    if result.isSat():
        return "COUNTEREXAMPLE"

    return "UNKNOWN"


def generate_codes(poly, n):
    args = [f"x{i}" for i in range(n)]
    expr = sp.pycode(poly.as_expr())

    python_code = (
        f"def evaluate({', '.join(args)}):\n"
        f"    return {expr}\n"
    )

    julia_code = (
        f"evaluate({', '.join(args)}) = "
        f"{expr.replace('**', '^')}\n"
    )

    return python_code, julia_code


def main():
    julia_checks = []
    candidates = []

    for line in QUEUE.open():
        item = json.loads(line)

        title = item["title"] or ""

        if not title.startswith(("18.642", "15.450")):
            counts["CATALOG_DEFERRED"] += 1
            continue

        counts["ACADEMIC_RECORDS"] += 1

        row = db.execute("""
            SELECT *
            FROM equations
            WHERE equation_id=? AND is_current=1
        """, (item["equation_id"],)).fetchone()

        if row is None:
            counts["STALE_RECORD"] += 1
            continue

        raw = normalize(row["source_text"])

        try:
            lhs, names, tree, poly = parse_polynomial(raw)
            counts["TYPED_POLYNOMIAL"] += 1

            path = source_file(row["document_id"])

            if not path:
                counts["SOURCE_FILE_UNCONFIRMED"] += 1
                continue

            page = page_text(path, row["page_number"])

            if raw not in page:
                counts["SOURCE_TEXT_UNCONFIRMED"] += 1
                continue

            counts["SOURCE_TEXT_MATCH"] += 1

            proof = formal_verify(tree, names, poly)

            counts["CVC5_" + proof] += 1

            if proof != "EQUIVALENT":
                continue

            pycode, jlcode = generate_codes(poly, len(names))

            namespace = {}
            exec(compile(pycode, "<generated>", "exec"), namespace)

            evaluate = namespace["evaluate"]

            vectors = []

            for _ in range(256):
                values = [
                    rng.randint(-20, 20)
                    for _ in names
                ]

                expected = int(
                    poly.eval(dict(zip(poly.gens, values)))
                )

                if evaluate(*values) != expected:
                    raise ValueError("PYTHON_MISMATCH")

                vectors.append((values, expected))

            eid = row["equation_id"]
            fn = f"formula_{eid}"

            julia_checks.append(
                jlcode.replace("evaluate(", fn + "(", 1)
            )

            for values, expected in vectors:
                args = ", ".join(
                    f'big"{v}"' for v in values
                )

                julia_checks.append(
                    f'@assert {fn}({args}) == big"{expected}"'
                )

            candidates.append({
                "equation_id": eid,
                "document_id": row["document_id"],
                "title": title,
                "page": row["page_number"],
                "source_path": path,
                "source_text": raw,
                "output": lhs,
                "inputs": names,
                "python": pycode,
                "julia": jlcode,
                "formal_equivalence": proof,
                "context_verified": False,
                "scientifically_verified": False
            })

        except Exception as exc:
            counts["BLOCKED"] += 1
            counts["REASON_" + type(exc).__name__] += 1
            if isinstance(exc, TypeError):
                import traceback
                with open("ERROR_DETAILS.log", "a") as err:
                    err.write(
                        f"EQUATION: {item['equation_id']}\\n"
                    )
                    err.write(traceback.format_exc())
                print("TYPE_ERROR:", repr(exc), flush=True)


    print("PYTHON_AND_CVC5_CANDIDATES:", len(candidates))

    if candidates:
        script = ROOT / "validate_bank.jl"

        script.write_text(
            "\n".join(julia_checks)
            + '\nprintln("JULIA_BANK_PASS")\n'
        )

        result = subprocess.run(
            [
                "julia",
                "--startup-file=no",
                "--threads=2",
                str(script)
            ],
            capture_output=True,
            text=True,
            timeout=300
        )

        print(result.stdout)
        print(result.stderr)

        if (
            result.returncode == 0
            and "JULIA_BANK_PASS" in result.stdout
        ):
            for item in candidates:
                item["numerical_cases"] = 256
                item["julia_validation"] = "PASS"

                dst = ROOT / "bank" / str(item["equation_id"])
                dst.mkdir(exist_ok=True)

                (dst / "formula.py").write_text(item["python"])
                (dst / "formula.jl").write_text(item["julia"])

                (dst / "metadata.json").write_text(
                    json.dumps(item, indent=2, ensure_ascii=False)
                )

            counts["CODE_BANK_ACCEPTED"] = len(candidates)
            counts["JULIA_CASES"] = len(candidates) * 256

        else:
            counts["JULIA_BATCH_FAILED"] += 1

    report = {
        "results": dict(counts),
        "new_scientifically_verified": 0,
        "production_database_modified": False,
        "llm_used": False
    }

    Path("DEVELOPER_REPORT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
