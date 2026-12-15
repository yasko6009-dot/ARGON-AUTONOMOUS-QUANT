from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cvc5
from cvc5 import Kind

from .programs import DIRECTIONAL, FEATURES, Program


BOUNDS = {
    "imbalance": (-100, 100),
    "spread": (0, 10_000),
    "microprice": (-10_000, 10_000),
    "ret1": (-10_000, 10_000),
    "ret3": (-10_000, 10_000),
    "ret6": (-10_000, 10_000),
    "ret12": (-10_000, 10_000),
    "ret24": (-10_000, 10_000),
    "volatility": (0, 10_000),
    "coverage": (0, 100),
}
MAX_SIGNAL_BPS = 100_000


@dataclass(frozen=True)
class Verification:
    accepted: bool
    reason: str
    solver_queries: int


def _make_solver() -> tuple[cvc5.TermManager, cvc5.Solver]:
    tm = cvc5.TermManager()
    solver = cvc5.Solver(tm)
    solver.setLogic("QF_NRA")
    solver.setOption("tlimit-per", "1000")
    return tm, solver


def _real(tm: cvc5.TermManager, value: int | str) -> cvc5.Term:
    return tm.mkReal(str(value))


def _term(node: Any, tm: cvc5.TermManager, variables: dict[str, cvc5.Term]) -> cvc5.Term:
    if isinstance(node, str):
        if node in variables:
            return variables[node]
        if node == "mzero":
            return tm.mkReal("0")
        try:
            return tm.mkReal(node)
        except RuntimeError as error:
            raise ValueError(f"unrecognized formal token: {node}") from error
    if len(node) == 2 and node[0] in FEATURES and node[1] == "$0":
        return variables[node[0]]
    name, *args = node
    terms = [_term(arg, tm, variables) for arg in args]
    if name == "madd":
        return tm.mkTerm(Kind.ADD, *terms)
    if name == "msub":
        return tm.mkTerm(Kind.SUB, *terms)
    if name == "mmul":
        return tm.mkTerm(
            Kind.MULT,
            tm.mkTerm(Kind.DIVISION, terms[0], _real(tm, 100)),
            terms[1],
        )
    if name == "mavg":
        return tm.mkTerm(
            Kind.DIVISION,
            tm.mkTerm(Kind.ADD, *terms),
            _real(tm, 2),
        )
    if name == "mneg":
        return tm.mkTerm(Kind.NEG, terms[0])
    return tm.mkTerm(Kind.DIVISION, terms[0], _real(tm, 2))


def _constraints(
    tm: cvc5.TermManager,
    solver: cvc5.Solver,
    variables: dict[str, cvc5.Term],
) -> None:
    for name in FEATURES:
        lo, hi = BOUNDS[name]
        solver.assertFormula(
            tm.mkTerm(Kind.GEQ, variables[name], _real(tm, lo))
        )
        solver.assertFormula(
            tm.mkTerm(Kind.LEQ, variables[name], _real(tm, hi))
        )


def verify(program: Program) -> Verification:
    if not program.features.intersection(DIRECTIONAL):
        return Verification(False, "no directional feature", 0)
    tm, solver = _make_solver()
    variables = {
        name: tm.mkConst(tm.getRealSort(), name)
        for name in FEATURES
    }
    _constraints(tm, solver, variables)
    try:
        expr = _term(program.body, tm, variables)
        mirror = dict(variables)
        for name in DIRECTIONAL:
            mirror[name] = tm.mkTerm(Kind.NEG, variables[name])
        mirrored_expr = _term(program.body, tm, mirror)
    except (RuntimeError, ValueError) as error:
        return Verification(False, f"formal translation failed: {error}", 0)

    zero = _real(tm, 0)
    solver.push()
    solver.assertFormula(
        tm.mkTerm(
            Kind.DISTINCT,
            tm.mkTerm(Kind.ADD, expr, mirrored_expr),
            zero,
        )
    )
    odd_status = solver.checkSat()
    solver.pop()
    if not odd_status.isUnsat():
        return Verification(
            False,
            f"odd-direction proof failed ({odd_status})",
            1,
        )

    solver.push()
    solver.assertFormula(tm.mkTerm(Kind.DISTINCT, expr, zero))
    nonzero_status = solver.checkSat()
    solver.pop()
    if not nonzero_status.isSat():
        return Verification(
            False,
            f"nonzero-direction proof failed ({nonzero_status})",
            2,
        )

    limit = _real(tm, MAX_SIGNAL_BPS)
    solver.push()
    solver.assertFormula(
        tm.mkTerm(
            Kind.OR,
            tm.mkTerm(Kind.GT, expr, limit),
            tm.mkTerm(Kind.LT, expr, tm.mkTerm(Kind.NEG, limit)),
        )
    )
    bounded_status = solver.checkSat()
    solver.pop()
    if not bounded_status.isUnsat():
        return Verification(
            False,
            f"signal bound proof failed ({bounded_status})",
            3,
        )
    return Verification(True, "bounded, nonzero, odd-direction", 3)


def equivalent(left: Program, right: Program) -> bool:
    if left.canonical == right.canonical:
        return True
    tm, solver = _make_solver()
    variables = {
        name: tm.mkConst(tm.getRealSort(), name)
        for name in FEATURES
    }
    try:
        difference = tm.mkTerm(
            Kind.SUB,
            _term(left.body, tm, variables),
            _term(right.body, tm, variables),
        )
    except (RuntimeError, ValueError):
        return False
    solver.assertFormula(tm.mkTerm(Kind.DISTINCT, difference, _real(tm, 0)))
    return solver.checkSat().isUnsat()
