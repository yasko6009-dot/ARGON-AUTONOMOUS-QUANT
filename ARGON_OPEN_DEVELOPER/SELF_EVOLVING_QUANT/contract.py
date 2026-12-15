import ast
import math

def policy_source(model, name="decide"):
    i,j,a,b,t = model

    return (
        f"def {name}(z):\n"
        f"    i = {i}\n"
        f"    j = {j}\n"
        f"    a = {a}\n"
        f"    b = {b}\n"
        f"    t = {t}\n"
        "    s = a*z[i] + b*z[j]\n"
        "    return 1 if s >= t else (-1 if s <= -t else 0)\n"
    )


def extract_model(source, dimensions):
    tree = ast.parse(source)

    functions = [
        x for x in tree.body
        if isinstance(x, ast.FunctionDef)
        and x.name == "decide"
    ]

    if not functions:
        raise ValueError("INVALID_FUNCTION_COUNT")

    if len(functions) != len(tree.body):
        raise ValueError("UNSUPPORTED_TOP_LEVEL_CODE")

    fn = functions[-1]

    if len(fn.body) != 7:
        raise ValueError("INVALID_POLICY_STRUCTURE")

    model = []

    for stmt, name in zip(fn.body[:5], "ijabt"):
        if not isinstance(stmt, ast.Assign):
            raise ValueError("INVALID_ASSIGNMENT")

        if len(stmt.targets) != 1:
            raise ValueError("INVALID_TARGET")

        target = stmt.targets[0]

        if not isinstance(target, ast.Name):
            raise ValueError("INVALID_TARGET")

        if target.id != name:
            raise ValueError("INVALID_VARIABLE")

        value = ast.literal_eval(stmt.value)

        if type(value) is not int:
            raise ValueError("INVALID_PARAMETER")

        model.append(value)

    model = tuple(model)

    i,j,a,b,t = model

    if not 0 <= i < dimensions:
        raise ValueError("INDEX_LIMIT")

    if not 0 <= j < dimensions:
        raise ValueError("INDEX_LIMIT")

    if not -5 <= a <= 5 or not -5 <= b <= 5:
        raise ValueError("COEFFICIENT_LIMIT")

    if not 1 <= t <= 500:
        raise ValueError("THRESHOLD_LIMIT")

    expected = ast.parse(policy_source(model)).body[0]

    if ast.dump(fn) != ast.dump(expected):
        raise ValueError("UNSUPPORTED_CODE_MUTATION")

    return model


def load_data(path):
    with open(path) as f:
        return [
            tuple(map(float,line.split()))
            for line in f if line.strip()
        ]


def score(rows, model):

    i,j,a,b,t = model

    active = {}
    base = []
    stress = []
    symbols = set()
    blocks = set()

    for row in rows:
        ts,end,symbol = row[:3]

        active = {
            s:e for s,e in active.items()
            if e > ts
        }

        if symbol in active or len(active) >= 3:
            continue

        signal = a*row[7+i] + b*row[7+j]

        side = (
            1 if signal >= t else
            -1 if signal <= -t else 0
        )

        if not side:
            continue

        base.append(row[3] if side > 0 else row[4])
        stress.append(row[5] if side > 0 else row[6])

        active[symbol] = end
        symbols.add(symbol)
        blocks.add(int(ts//300))

    gain = sum(max(x,0) for x in stress)
    loss = sum(max(-x,0) for x in stress)

    return {
        "trades":len(stress),
        "base":sum(base),
        "stress":sum(stress),
        "pf":gain/loss if loss else None,
        "markets":len(symbols),
        "blocks":len(blocks),
        "best_removed":sum(stress)-max(stress)
            if stress else 0
    }


def qualified(result):
    return (
        result["trades"] >= 20
        and result["base"] > 0
        and result["stress"] > 0
        and result["best_removed"] > 0
        and result["markets"] >= 3
        and result["blocks"] >= 3
        and result["pf"] is not None
        and result["pf"] > 1.20
    )
