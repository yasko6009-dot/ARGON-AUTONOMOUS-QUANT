import ast
import os
import time
import json
import math
import hashlib
import random
import subprocess

from pathlib import Path

import numpy as np
import cvc5
from cvc5 import Kind

from argon_live.programs import parse_program

ROOT = Path.cwd()
SRC = Path(os.environ["ARGON_QUANT"])
STATE = SRC / "state"

HORIZON = 300
FORWARD_WINDOW = 900
MAX_POSITIONS = 3
NOTIONAL = 100.0

rng = random.Random(2026)


def read_labels():
    rows = {}

    with (STATE/"matured_labels.jsonl").open() as f:
        for line in f:
            try:
                r = json.loads(line)

                required = [
                    "ts", "resolved_ts",
                    "long_base_bps", "short_base_bps",
                    "long_stress_bps", "short_stress_bps"
                ]

                if not all(
                    math.isfinite(float(r[k]))
                    for k in required
                ):
                    continue

                if len(r["features"]) != 10:
                    continue

                if not np.isfinite(r["features"]).all():
                    continue

                if r["resolved_ts"] < r["ts"] + HORIZON - 1:
                    continue

                if r["resolved_ts"] > time.time():
                    continue

                key = (r["symbol"], r["ts"])
                rows[key] = r

            except (ValueError, TypeError, KeyError):
                continue

    return sorted(
        rows.values(),
        key=lambda r: (r["ts"], r["symbol"])
    )


def strings(obj):
    if isinstance(obj, str):
        if obj.strip().startswith("(lambda"):
            yield obj.strip()

    elif isinstance(obj, list):
        for x in obj:
            yield from strings(x)

    elif isinstance(obj, dict):
        for k,v in obj.items():
            yield from strings(k)
            yield from strings(v)


def load_programs(X):
    path = STATE/"verified_programs.json"

    registry = json.loads(path.read_text())
    sources = list(dict.fromkeys(strings(registry)))

    programs = []
    outputs = []

    for source in sources:
        try:
            p = parse_program(source)
            v = np.asarray(p.evaluate(X),dtype=float)

            if v.ndim == 0:
                v = np.full(len(X),float(v))

            if v.shape != (len(X),):
                continue

            if not np.isfinite(v).all():
                continue

            if np.std(v) < 1e-10:
                continue

            programs.append(source)
            outputs.append(v)

        except Exception as e:
            print("PROGRAM_REJECTED:",str(e)[:150])

    if not programs:
        raise RuntimeError("NO_USABLE_VERIFIED_DSL_PROGRAMS")

    return programs,np.column_stack(outputs)


def encode(values, scales):
    z = np.clip(values/scales*20,-100,100)
    return np.trunc(z).astype(np.int64)


def write_data(path, rows, Z, symbols):
    with path.open("w") as f:
        for r,z in zip(rows,Z):

            values = [
                r["ts"],
                r["resolved_ts"],
                symbols[r["symbol"]],
                r["long_base_bps"],
                r["short_base_bps"],
                r["long_stress_bps"],
                r["short_stress_bps"],
                *map(int,z)
            ]

            f.write("\t".join(map(str,values))+"\n")


def generate_policy(model):
    i,j,a,b,t = model

    return (
        "def decide(z):\n"
        f"    s = ({a}) * z[{i}] + ({b}) * z[{j}]\n"
        f"    return 1 if s >= {t} else "
        f"(-1 if s <= -{t} else 0)\n"
    )


def prove_policy(code, model, dimensions):
    tm = cvc5.TermManager()
    solver = cvc5.Solver(tm)

    solver.setLogic("QF_LIA")
    solver.setOption("tlimit-per","3000")

    z = [
        tm.mkConst(tm.getIntegerSort(),f"z{k}")
        for k in range(dimensions)
    ]

    def n(v):
        return tm.mkInteger(int(v))

    def term(kind,*args):
        return tm.mkTerm(kind,*args)

    for x in z:
        solver.assertFormula(term(Kind.GEQ,x,n(-100)))
        solver.assertFormula(term(Kind.LEQ,x,n(100)))

    tree = ast.parse(code).body[0]
    env = {}

    def translate(node):
        if isinstance(node,ast.Constant):
            return n(node.value)

        if isinstance(node,ast.Name):
            return env[node.id]

        if isinstance(node,ast.Subscript):
            return z[node.slice.value]

        if isinstance(node,ast.UnaryOp):
            return term(
                Kind.SUB,n(0),translate(node.operand)
            )

        if isinstance(node,ast.BinOp):
            ops = {
                ast.Add:Kind.ADD,
                ast.Mult:Kind.MULT
            }

            return term(
                ops[type(node.op)],
                translate(node.left),
                translate(node.right)
            )

        if isinstance(node,ast.Compare):
            ops = {
                ast.GtE:Kind.GEQ,
                ast.LtE:Kind.LEQ
            }

            return term(
                ops[type(node.ops[0])],
                translate(node.left),
                translate(node.comparators[0])
            )

        if isinstance(node,ast.IfExp):
            return term(
                Kind.ITE,
                translate(node.test),
                translate(node.body),
                translate(node.orelse)
            )

        raise ValueError(type(node).__name__)

    assignment,ret = tree.body

    env["s"] = translate(assignment.value)
    actual = translate(ret.value)

    i,j,a,b,t = model

    expected_signal = term(
        Kind.ADD,
        term(Kind.MULT,n(a),z[i]),
        term(Kind.MULT,n(b),z[j])
    )

    expected = term(
        Kind.ITE,
        term(Kind.GEQ,expected_signal,n(t)),
        n(1),
        term(
            Kind.ITE,
            term(Kind.LEQ,expected_signal,n(-t)),
            n(-1),n(0)
        )
    )

    solver.assertFormula(
        term(Kind.NOT,term(Kind.EQUAL,actual,expected))
    )

    return solver.checkSat().isUnsat()


def check_python(code, model, dimensions):
    env = {}
    exec(compile(code,"<generated-policy>","exec"),env)

    i,j,a,b,t = model

    for _ in range(10000):
        z = [
            rng.randint(-100,100)
            for _ in range(dimensions)
        ]

        s = a*z[i]+b*z[j]

        expected = (
            1 if s >= t else
            -1 if s <= -t else 0
        )

        assert env["decide"](z) == expected

    return env["decide"]


def evolve(rows):
    X = np.asarray(
        [r["features"] for r in rows],
        dtype=float
    )

    cutoff = rows[int(len(rows)*0.70)]["ts"]

    train_ids = [
        k for k,r in enumerate(rows)
        if r["resolved_ts"] < cutoff
    ]

    valid_ids = [
        k for k,r in enumerate(rows)
        if r["ts"] >= cutoff
    ]

    if len(train_ids)<200 or len(valid_ids)<100:
        print("INSUFFICIENT_CHRONOLOGICAL_DATA")
        return None

    programs,V = load_programs(X)

    # Scaling is fitted exclusively on training data.
    scales = np.maximum(
        np.median(np.abs(V[train_ids]),axis=0),
        1e-8
    )

    Z = encode(V,scales)

    symbols = {
        s:i for i,s in enumerate(
            sorted({r["symbol"] for r in rows})
        )
    }

    write_data(
        ROOT/"train.tsv",
        [rows[i] for i in train_ids],
        Z[train_ids],symbols
    )

    write_data(
        ROOT/"validation.tsv",
        [rows[i] for i in valid_ids],
        Z[valid_ids],symbols
    )

    print(
        "JULIA_EVOLUTION_START",
        "PROGRAMS",len(programs),
        "TRAIN",len(train_ids),
        "VALIDATION",len(valid_ids),
        flush=True
    )

    result = subprocess.run(
        [
            "julia","--startup-file=no",
            "--threads=2","evolution.jl",
            "train.tsv","validation.tsv"
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False
    )


    if result.stderr:
        print("JULIA_STDERR:", result.stderr, flush=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"JULIA_EVOLUTION_FAILED: {result.returncode}"
        )

    print(result.stdout,flush=True)

    selected = [
        line for line in result.stdout.splitlines()
        if line.startswith("SELECTED\t")
    ]

    if not selected:
        return None

    fields = selected[-1].split("\t")

    i,j,a,b,t = map(int,fields[1:6])

    # Julia indexing starts at one.
    model = (i-1,j-1,a,b,t)

    code = generate_policy(model)

    assert prove_policy(code,model,len(programs))
    check_python(code,model,len(programs))

    metadata = {
        "programs":programs,
        "scales":scales.tolist(),
        "model":model,
        "calibration_status":fields[6],
        "train_stress_bps":float(fields[7]),
        "validation_stress_bps":float(fields[8]),
        "validation_trades":int(fields[9]),
        "cvc5_policy_equivalence":"PASS",
        "python_tests":10000,
        "frozen_at":time.time()
    }

    identity = hashlib.sha256(
        (code+json.dumps(metadata)).encode()
    ).hexdigest()[:16]

    dst = ROOT/"bank"/identity
    dst.mkdir()

    (dst/"policy.py").write_text(code)
    (dst/"metadata.json").write_text(
        json.dumps(metadata,indent=2)
    )

    print("NEW_SOURCE_CODE:",dst/"policy.py")
    print("CVC5_FORMAL_VALIDATION: PASS")
    print("PYTHON_TESTS: 10000/10000")
    print("MODEL_FROZEN:",identity)

    return dst,metadata,code


def forward_score(rows,meta,code):
    if not rows:
        return {
            "trades":0,
            "base_net_usdt":0.0,
            "stress_net_usdt":0.0
        }

    X = np.asarray(
        [r["features"] for r in rows],
        dtype=float
    )

    values = []

    for source in meta["programs"]:
        p = parse_program(source)
        v = np.asarray(p.evaluate(X),dtype=float)

        if v.ndim==0:
            v = np.full(len(X),float(v))

        if v.shape != (len(X),):
            raise ValueError("FORWARD_SHAPE_MISMATCH")

        values.append(v)

    V = np.column_stack(values)

    finite = np.isfinite(V).all(axis=1)
    V = np.where(np.isfinite(V),V,0)

    Z = encode(V,np.asarray(meta["scales"]))

    env = {}
    exec(compile(code,"<frozen-policy>","exec"),env)

    active = {}
    base = []
    stress = []
    markets = set()

    for r,z,ok in zip(rows,Z,finite):

        if not ok:
            continue

        active = {
            s:end for s,end in active.items()
            if end>r["ts"]
        }

        symbol = r["symbol"]

        if symbol in active:
            continue

        if len(active)>=MAX_POSITIONS:
            continue

        side = env["decide"](z)

        if not side:
            continue

        direction = "long" if side>0 else "short"

        base.append(
            r[direction+"_base_bps"]*NOTIONAL/10000
        )

        stress.append(
            r[direction+"_stress_bps"]*NOTIONAL/10000
        )

        active[symbol] = r["resolved_ts"]
        markets.add(symbol)

    wins = sum(max(x,0) for x in stress)
    losses = sum(max(-x,0) for x in stress)

    pf = wins/losses if losses else None

    return {
        "trades":len(stress),
        "markets":len(markets),
        "base_net_usdt":sum(base),
        "stress_net_usdt":sum(stress),
        "stress_profit_factor":pf,
        "wins":sum(x>0 for x in stress),
        "losses":sum(x<0 for x in stress),
        "best_removed_stress_usdt":
            sum(stress)-max(stress) if stress else 0
    }


def report(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def main():
    while True:
        try:
            rows = read_labels()

            print("LIVE_LABELS_AVAILABLE:",len(rows))

            if len(rows)<500:
                time.sleep(30)
                continue

            candidate = evolve(rows)

            if candidate is None:
                print("NO_MODEL_RETRY_WITH_NEW_DATA")
                time.sleep(120)
                continue

            dst,meta,code = candidate

            start = meta["frozen_at"]
            end = start+FORWARD_WINDOW

            print("FRESH_LIVE_FORWARD_STARTED")

            while True:
                now = time.time()

                fresh = [
                    r for r in read_labels()
                    if start<=r["ts"]<end
                ]

                metrics = forward_score(
                    fresh,meta,code
                )

                complete = now>=end+HORIZON+60

                passed = (
                    complete
                    and metrics["trades"]>=30
                    and metrics["markets"]>=3
                    and metrics["base_net_usdt"]>0
                    and metrics["stress_net_usdt"]>0
                    and metrics.get("stress_profit_factor",0)
                    is not None
                    and metrics.get("stress_profit_factor",0)>1.20
                    and metrics.get(
                        "best_removed_stress_usdt",0
                    )>0
                )

                status = {
                    "model":dst.name,
                    "mode":"LIVE_LABEL_FORWARD_SIMULATION",
                    "fresh_labels":len(fresh),
                    "completed":complete,
                    "research_gate_pass":passed,
                    "metrics":metrics,
                    "real_orders":0,
                    "production_modified":False,
                    "llm_used":False
                }

                report(ROOT/"CURRENT_STATUS.json",status)
                report(dst/"forward_result.json",status)

                print(json.dumps(status),flush=True)

                if complete:
                    break

                time.sleep(30)

        except KeyboardInterrupt:
            break

        except Exception:
            import traceback
            traceback.print_exc()
            time.sleep(60)


if __name__=="__main__":
    main()
