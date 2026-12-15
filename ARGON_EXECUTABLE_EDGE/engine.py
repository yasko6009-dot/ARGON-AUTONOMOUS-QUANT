# DYNAMIC_PAPER_FEEDBACK_V1
import os
import sys
import time
import math
import json
import sqlite3
import hashlib
import traceback

from pathlib import Path
from contextlib import closing

import numpy as np

from program_evolution import (
    LEARNING_RULES,
    evaluate_program,
    evolve_program_sets,
    program_key,
    semantic_program_set_key,
)
from independent_sampling import (
    MIN_LABEL_GAP_MS,
    nonoverlapping_training_mask,
)

ROOT = Path(__file__).resolve().parent

LIVE = (
    Path.home()
    / "ARGON_LIVE_AUTONOMOUS_V1_20261212_001423"
)

os.environ["ARGON_ORIGINAL"] = str(
    Path.home()
    / "ARGON_V83_CORRECTED_20261211_143141"
)

sys.path.insert(0, str(LIVE))

from live_store import unpack
from live_collector import fresh
from adaptive_execution import fill, roundtrip, mid
from live_validation import verify_ledger
from research_data import (
    FEE, FUNDING, HORIZON, NOTIONAL, MAX_POS, LATENCY
)

assert HORIZON == 300
assert MAX_POS == 4
assert LATENCY == 1

DB = LIVE / "results/live/live.sqlite"

STEP = 15000
HOLD = 300000
LAT = 1000
TAIL = HOLD + LAT
TEST = 3600000

FLOORS = (40, 60, 80)

STATE = ROOT / "state.json"
ACTIVE = ROOT / "active.json"

TRUSTED = [
    Path(__file__).resolve(),
    ROOT / "program_evolution.py",
    ROOT / "temporal_weighting.py",
    ROOT / "independent_sampling.py",
    LIVE / "adaptive_execution.py",
    LIVE / "live_validation.py",
    LIVE / "paper_engine.py",
    LIVE / "research_data.py",
    LIVE / "live_collector.py",
    LIVE / "live_store.py"
]

def fingerprint():
    h = hashlib.sha256()

    for p in TRUSTED:
        h.update(p.read_bytes())

    return h.hexdigest()

def now():
    return time.time_ns() // 1000000

def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    os.replace(tmp, path)

def load(path, default=None):
    if not path.exists():
        return default

    return json.loads(path.read_text())

def connect():
    db = sqlite3.connect(
        DB.as_uri() + "?mode=ro",
        uri=True,
        timeout=30
    )

    db.execute("PRAGMA query_only=ON")

    return db

def watermark():
    with closing(connect()) as db:
        return db.execute(
            "SELECT max(t) FROM features"
        ).fetchone()[0] or 0

def quote(book, t):
    return (
        book is not None
        and fresh(book, t)
    )

def executable_outcome(t, s, side, b0, b1, b2):
    """
    State:
      -2 = ineligible at decision time
      -1 = unverifiable execution
       0 = order not filled
       1 = completed trade
    """

    if not quote(b0, t):
        return -2, None, 0.

    estimate = roundtrip(b0, side)

    if estimate is None:
        return -2, None, 0.

    qty, _, estimated_cost = estimate

    total = 0.
    limit = None

    for price, size in b0[
        "a" if side > 0 else "b"
    ]:
        total += size
        limit = price

        if total >= qty * (1 - 1e-10):
            break

    if limit is None:
        return -2, None, estimated_cost

    if b1 is None:
        return -1, None, estimated_cost

    entry_book = b1.get(s)

    if (
        not quote(entry_book, t + LAT)
        or entry_book["epoch"] != b0["epoch"]
    ):
        return 0, None, estimated_cost

    entry = fill(
        entry_book,
        side,
        quantity=qty,
        limit=limit
    )

    if entry is None:
        return 0, None, estimated_cost

    entry_cash = float(entry[1])

    if entry_cash > NOTIONAL * (1 + 1e-10):
        return 0, None, estimated_cost

    if b2 is None:
        return -1, None, estimated_cost

    exit_book = b2.get(s)

    if not quote(exit_book, t + TAIL):
        return -1, None, estimated_cost

    lots = qty / exit_book["lot"]

    if (
        qty < exit_book["minimum"]
        or abs(lots - round(lots)) > 1e-6
    ):
        return -1, None, estimated_cost

    liquidation = fill(
        exit_book,
        -side,
        quantity=qty
    )

    if liquidation is None:
        return -1, None, estimated_cost

    exit_cash = float(liquidation[1])

    fees = (
        entry_cash + exit_cash
    ) * FEE / 10000

    funding = entry_cash * FUNDING / 10000

    gross = side * (exit_cash - entry_cash)

    mid_gross = side * qty * (
        mid(exit_book) - mid(entry_book)
    )

    spread = qty * (
        entry_book["a"][0][0]
        - entry_book["b"][0][0]
        + exit_book["a"][0][0]
        - exit_book["b"][0][0]
    ) / 2

    book_cost = mid_gross - gross

    ledger = {
        "symbol": s,
        "side": side,
        "quantity": float(qty),
        "decision_ms": t,
        "entry_ms": t + LAT,
        "entry_limit": float(limit),
        "exit_decision_ms": t + HOLD,
        "exit_ms": t + TAIL,
        "entry_usd": entry_cash,
        "exit_usd": exit_cash,
        "gross_usd": gross,
        "mid_gross_usd": mid_gross,
        "book_cost_usd": book_cost,
        "spread_usd": spread,
        "slippage_usd": book_cost - spread,
        "fees_usd": fees,
        "funding_usd": funding,
        "net_usd": gross - fees - funding,
        "entry_latency_ms": LAT,
        "exit_latency_ms": LAT
    }

    return 1, ledger, estimated_cost

def read_panel(start, stop, limit=720):
    records = []
    good_times = []

    sql = """
    WITH selected AS (
        SELECT t,data
        FROM features
        WHERE t>=? AND t<?
          AND t % 15000=0
        ORDER BY t DESC
        LIMIT ?
    )
    SELECT f.t,f.data,b0.books,b1.books,b2.books
    FROM selected f
    LEFT JOIN frames b0 ON b0.t=f.t
    LEFT JOIN frames b1 ON b1.t=f.t+1000
    LEFT JOIN frames b2 ON b2.t=f.t+301000
    ORDER BY f.t
    """

    with closing(connect()) as db:
        cursor = db.execute(
            sql, (start, stop, limit)
        )

        for t, fb, q0, q1, q2 in cursor:
            if q0 is None:
                continue

            rows = unpack(fb)
            b0 = unpack(q0)
            b1 = unpack(q1) if q1 else None
            b2 = unpack(q2) if q2 else None

            count = 0

            for s, r in sorted(rows.items()):
                x = r.get("x", [])

                if len(x) != 17:
                    continue

                if not all(
                    math.isfinite(v) for v in x
                ):
                    continue

                book = b0.get(s)

                if not quote(book, t):
                    continue

                a = executable_outcome(
                    t, s, 1, book, b1, b2
                )

                b = executable_outcome(
                    t, s, -1, book, b1, b2
                )

                if a[0] == -2 and b[0] == -2:
                    continue

                extra = [
                    float(r["spread"]),
                    float(r["vol"]),
                    float(a[2]),
                    float(b[2])
                ]

                if not all(
                    math.isfinite(v) for v in extra
                ):
                    continue

                records.append(
                    (t, s, x + extra, a, b)
                )

                count += 1

            if count >= 4:
                good_times.append(t)

    if not records:
        return None

    X = np.asarray(
        [r[2] for r in records],
        dtype=np.float64
    )

    # Fixed symbolic basis.
    # Models evolve by selecting mathematical terms.
    Z = np.clip(X[:, :17], -10, 10)

    pairs = [
        Z[:, i] * Z[:, j]
        for i in range(17)
        for j in range(i + 1, 17)
    ]

    design = np.column_stack([
        X,
        np.tanh(Z),
        Z * np.abs(Z),
        *pairs
    ])

    states = np.asarray([
        [r[3][0], r[4][0]]
        for r in records
    ])

    target = np.zeros(
        (len(records), 2), dtype=float
    )

    for i, r in enumerate(records):
        for j in range(2):
            tr = r[3+j][1]

            if tr is not None:
                target[i, j] = (
                    tr["net_usd"] / NOTIONAL * 10000
                )

    return {
        "records": records,
        "X": design,
        "t": np.asarray([r[0] for r in records]),
        "states": states,
        "target": target,
        "good_times": good_times
    }

def opportunity(panel):
    print("\n===== EXECUTABLE OPPORTUNITY AUDIT =====")

    for j, name in enumerate(("LONG", "SHORT")):
        trades = [
            r[3+j][1]
            for r in panel["records"]
            if r[3+j][0] == 1
        ]

        if not trades:
            print(name, "NO_VERIFIABLE_TRADES")
            continue

        net = np.asarray([
            tr["net_usd"] for tr in trades
        ])

        print(
            name,
            "EXECUTABLE:", len(trades),
            "POSITIVE_PCT:",
            round(100 * np.mean(net > 0), 3),
            "MEAN_NET_USD:",
            round(float(net.mean()), 6)
        )

        for floor in FLOORS:
            stress = np.asarray([
                min(
                    tr["net_usd"],
                    tr["mid_gross_usd"]
                    - floor * tr["entry_usd"] / 10000
                )
                for tr in trades
            ])

            print(
                name,
                "COST_FLOOR:", floor,
                "POSITIVE_PCT:",
                round(
                    100 * np.mean(stress > 0), 3
                )
            )

    print(
        "AUDIT_ONLY: "
        "historical opportunities are not predictions"
    )

LEARNING_RULES = (*LEARNING_RULES, "recency_weighted_ridge")


def fit(
    panel, train, columns, alpha, programs=None,
    learning_rule="ridge"
):
    if learning_rule not in LEARNING_RULES:
        raise ValueError(f"Unknown learning rule: {learning_rule}")
    from temporal_weighting import (
        exponential_half_life_weights,
        fit_recency_weighted_ridge,
    )
    from independent_sampling import (
        MIN_LABEL_GAP_MS,
        nonoverlapping_training_mask,
    )

    programs = programs or []
    if len(programs) > 4:
        raise ValueError("Expression program count exceeds the search budget")

    x = panel["X"][:, columns]
    if programs:
        synthesized = np.column_stack([
            evaluate_program(program, panel["X"])
            for program in programs
        ])
        x = np.column_stack((x, synthesized))
    symbols = [record[1] for record in panel["records"]]
    independent_train = nonoverlapping_training_mask(
        panel["t"], symbols, train, MIN_LABEL_GAP_MS
    )
    if not independent_train.any():
        return None

    if learning_rule == "recency_weighted_ridge":
        training_weights = exponential_half_life_weights(
            panel["t"][independent_train]
        )
        mean = np.average(
            x[independent_train], axis=0, weights=training_weights
        )
        scale = np.sqrt(np.average(
            (x[independent_train] - mean) ** 2,
            axis=0,
            weights=training_weights,
        ))
        scale = np.maximum(scale, 1e-8)
    else:
        mean = x[independent_train].mean(axis=0)
        scale = np.maximum(
            x[independent_train].std(axis=0), 1e-8
        )

    z = np.clip(
        (x - mean) / scale, -10, 10
    )

    z = np.column_stack([
        np.ones(len(z)), z
    ])

    coefficients = []

    for side in range(2):
        eligible = train & (
            panel["states"][:, side] >= 0
        )
        mask = nonoverlapping_training_mask(
            panel["t"], symbols, eligible, MIN_LABEL_GAP_MS
        )

        a = z[mask]

        if len(a) < 128:
            return None

        y = panel["target"][mask, side]
        if learning_rule == "recency_weighted_ridge":
            beta = fit_recency_weighted_ridge(
                z,
                panel["target"][:, side],
                panel["t"],
                mask,
                alpha,
            )
            coefficients.append(beta.tolist())
            continue

        reg = alpha * np.eye(a.shape[1])
        if learning_rule == "correlation_adaptive_ridge":
            signal = np.abs(a[:, 1:].T @ y) / max(len(a), 1)
            positive = signal[signal > 1e-12]
            baseline = (
                float(np.median(positive))
                if len(positive) else 1e-12
            )
            weights = np.clip(
                np.sqrt(
                    baseline
                    / np.maximum(signal, baseline * 1e-3)
                ),
                .25,
                4.,
            )
            reg[1:, 1:] = alpha * np.diag(weights)
        reg[0, 0] = 1e-8

        beta = np.linalg.solve(
            a.T @ a + reg,
            a.T @ y
        )

        coefficients.append(beta.tolist())

    return {
        "columns": list(map(int, columns)),
        "alpha": float(alpha),
        "programs": programs,
        "learning_rule": learning_rule,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "beta": coefficients
    }

def predict(panel, model):
    x = panel["X"][:, model["columns"]]
    programs = model.get("programs", [])
    if programs:
        synthesized = np.column_stack([
            evaluate_program(program, panel["X"])
            for program in programs
        ])
        x = np.column_stack((x, synthesized))
    z = np.clip(
        (
            x - np.asarray(model["mean"])
        ) / np.asarray(model["scale"]),
        -10, 10
    )

    z = np.column_stack([
        np.ones(len(z)), z
    ])

    return z @ np.asarray(model["beta"]).T

def score_ledger(trades, attempted, unknown):
    net = sum(
        r["net_usd"] for r in trades
    )

    gains = sum(
        max(0., r["net_usd"])
        for r in trades
    )

    losses = sum(
        max(0., -r["net_usd"])
        for r in trades
    )

    stress = {
        str(floor): float(sum(
            min(
                r["net_usd"],
                r["mid_gross_usd"]
                - floor * r["entry_usd"] / 10000
            )
            for r in trades
        ))
        for floor in FLOORS
    }

    return {
        "trades": len(trades),
        "attempted": attempted,
        "unverifiable": unknown,
        "net_usd": float(net),
        "profit_factor": (
            float(gains / losses)
            if losses else None
        ),
        "stress": stress
    }

def replay(panel, scores, mask, threshold):
    records = panel["records"]
    states = panel["states"]

    indexes = np.flatnonzero(mask)

    groups = {}

    for i in indexes:
        groups.setdefault(
            records[i][0], []
        ).append(i)

    busy = {}
    ledger = []
    unknown = 0
    attempted = 0

    for t, ids in sorted(groups.items()):
        busy = {
            s: until
            for s, until in busy.items()
            if until > t
        }

        candidates = []

        for i in ids:
            symbol = records[i][1]

            if symbol in busy:
                continue

            for j in range(2):
                # Only decision-time eligibility is used.
                # Future execution outcomes are not used
                # to select or rank an order.
                if states[i, j] == -2:
                    continue

                value = float(scores[i, j])

                if value > threshold:
                    candidates.append(
                        (value, i, j)
                    )

        candidates.sort(reverse=True)

        attempted_symbols = set()

        for _, i, j in candidates:
            if len(busy) >= MAX_POS:
                break

            symbol = records[i][1]

            if (
                symbol in busy
                or symbol in attempted_symbols
            ):
                continue

            attempted_symbols.add(symbol)

            attempted += 1

            state, trade, _ = records[i][3+j]

            if state == 0:
                busy[symbol] = t + LAT
                continue

            if state == -1:
                unknown += 1
                busy[symbol] = 10**20
                continue

            if state == 1:
                busy[symbol] = t + TAIL
                ledger.append(trade)

    ledger.sort(
        key=lambda r: r["exit_ms"]
    )

    return (
        score_ledger(
            ledger, attempted, unknown
        ),
        ledger
    )


def replay_counterfactual_thresholds(
    panel, scores, selected_threshold
):
    results = {}
    mask = np.ones(len(scores), dtype=bool)
    for threshold in (0., 1., 3., 5.):
        if math.isclose(
            threshold,
            selected_threshold,
            rel_tol=0.,
            abs_tol=1e-12,
        ):
            continue
        results[str(threshold)] = replay(
            panel, scores, mask, threshold
        )
    return results


def development_pass(m):
    return (
        m["trades"] >= 6
        and m["unverifiable"] == 0
        and m["net_usd"] > 0
        and m["stress"]["40"] > 0
    )

def completed_paper_history():
    history = []
    last_stop = 0

    for path in sorted(
        (ROOT / "reports").glob("*/paper.json")
    ):
        try:
            report = load(path)
            manifest = load(path.parent / "frozen.json")
            candidate = manifest["candidate"]
            metrics = report["metrics"]

            if (
                manifest["start"] < last_stop
                or report["status"] not in (
                    "EXPLORATORY_COMPLETED",
                    "REJECTED",
                    "QUALIFIED"
                )
                or not {"40", "60", "80"} <= set(metrics["stress"])
            ):
                continue

            entry = {
                "columns": candidate["model"]["columns"],
                "alpha": candidate["model"]["alpha"],
                "programs": candidate["model"].get("programs", []),
                "learning_rule": candidate["model"].get(
                    "learning_rule", "ridge"
                ),
                "threshold": candidate["threshold"],
                "metrics": metrics,
                "counterfactual": False,
            }
            history.append(entry)
            for threshold, alternative_metrics in report.get(
                "counterfactual_thresholds", {}
            ).items():
                if (
                    not isinstance(alternative_metrics, dict)
                    or not {"40", "60", "80"} <= set(
                        alternative_metrics.get("stress", {})
                    )
                ):
                    continue
                history.append({
                    **entry,
                    "threshold": float(threshold),
                    "metrics": alternative_metrics,
                    "counterfactual": True,
                })
            last_stop = manifest["stop"]

        except (OSError, ValueError, KeyError, TypeError):
            continue

    return history

def paper_penalty(model, threshold, history):
    penalty = 0.
    columns = set(model["columns"])

    for result in history:
        if not math.isclose(
            result["threshold"], threshold,
            rel_tol=0., abs_tol=1e-12
        ):
            continue

        prior_columns = set(result["columns"])
        union = columns | prior_columns
        similarity = (
            len(columns & prior_columns) / len(union)
            if union else 0.
        )

        regularization_similarity = math.exp(
            -abs(math.log(model["alpha"] / result["alpha"]))
        )
        programs = {
            program_key(program)
            for program in model.get("programs", [])
        }
        prior_programs = {
            program_key(program)
            for program in result.get("programs", [])
        }
        if programs or prior_programs:
            program_union = programs | prior_programs
            program_similarity = (
                len(programs & prior_programs) / len(program_union)
                if program_union else 0.
            )
            similarity = .5 * similarity + .5 * program_similarity
        if (
            model.get("learning_rule", "ridge")
            != result.get("learning_rule", "ridge")
        ):
            similarity *= .75
        if similarity < .5:
            continue
        metrics = result["metrics"]
        trades = metrics["trades"]

        if metrics["unverifiable"]:
            continue

        stressed_net = min(
            metrics["stress"][floor]
            for floor in ("40", "60", "80")
        )

        if stressed_net < 0:
            penalty += (
                -stressed_net
                * trades / (trades + 20)
                * similarity
                * regularization_similarity
            )

    return float(penalty)


def learning_rule_probabilities(history, rules):
    """Allocate search draws from shrunk, mature paper outcomes."""
    rules = tuple(dict.fromkeys(rules))
    if not rules:
        raise ValueError("At least one learning rule is required")

    totals = {rule: [0., 0.] for rule in rules}
    for result in history:
        if result.get("counterfactual", False):
            continue
        rule = result.get("learning_rule", "ridge")
        if rule not in totals:
            continue
        metrics = result["metrics"]
        if metrics.get("unverifiable", 0):
            continue
        attempts = max(0, int(metrics.get("attempted", 0)))
        if attempts == 0:
            continue
        stressed_net = min(
            metrics["stress"][floor]
            for floor in ("40", "60", "80")
        )
        totals[rule][0] += stressed_net
        totals[rule][1] += attempts

    scores = np.asarray([
        totals[rule][0] / (20. + totals[rule][1])
        for rule in rules
    ])
    weights = np.exp(np.clip(scores, -5., 5.))
    weights /= weights.sum()
    probabilities = .5 * weights + .5 / len(rules)
    return {
        rule: float(probability)
        for rule, probability in zip(rules, probabilities)
    }

def update_parent_feedback(state, manifest, report):
    model = manifest["candidate"]["model"]
    columns = model["columns"]
    programs = model.get("programs", [])
    learning_rule = model.get("learning_rule", "ridge")

    def same_model(parent):
        return (
            parent["columns"] == columns
            and parent.get("learning_rule", "ridge") == learning_rule
            and [
                program_key(program)
                for program in parent.get("programs", [])
            ] == [program_key(program) for program in programs]
        )

    parents = [
        parent for parent in state.get("parents", [])
        if not same_model(parent)
    ]

    if report["status"] == "QUALIFIED":
        retained = {
            "columns": columns,
            "alpha": model["alpha"]
        }
        if programs:
            retained["programs"] = programs
        if learning_rule != "ridge":
            retained["learning_rule"] = learning_rule
        parents.insert(0, retained)
        state["last_qualified_generation"] = state.get(
            "generation", 0
        )
        print("PAPER_FEEDBACK: QUALIFIED_PARENT_RETAINED")
    elif report["status"] == "REJECTED":
        print("PAPER_FEEDBACK: REJECTED_PARENT_REMOVED")
    elif report["status"] == "EXPLORATORY_COMPLETED":
        print("PAPER_FEEDBACK: EXPLORATORY_PARENT_NOT_PROMOTED")

    state["parents"] = parents[:8]

    qualified = state.get("qualified_parents", [])
    if report["status"] in ("REJECTED", "QUALIFIED"):
        qualified = [
            parent for parent in qualified
            if not same_model(parent)
        ]
    if report["status"] == "QUALIFIED":
        qualified.insert(0, retained)
    state["qualified_parents"] = qualified[:8]

def search(panel, state):
    t = panel["t"]
    times = np.unique(t)

    if len(times) < 240:
        print(
            "INSUFFICIENT_HISTORY:",
            len(times), "/ 240 decision timestamps"
        )
        return None, state

    a = times[int(len(times) * .50)]
    b = times[int(len(times) * .75)]

    train = t + TAIL < a

    dev_a = (
        (t >= a)
        & (t + TAIL < b)
    )

    dev_b = t >= b

    if min(
        len(np.unique(t[m]))
        for m in (train, dev_a, dev_b)
    ) < 40:
        print("INSUFFICIENT_PURGED_HISTORY")
        return None, state

    print(
        "TRAIN_DEV_A_DEV_B:",
        int(train.sum()),
        int(dev_a.sum()),
        int(dev_b.sum())
    )

    generation = state.get("generation", 0) + 1
    last_qualified_generation = int(
        state.get("last_qualified_generation", 0)
    )
    stagnation = min(
        6, max(0, generation - 1 - last_qualified_generation)
    )

    rng = np.random.default_rng(
        20261213 + generation
    )

    dimension = panel["X"].shape[1]
    paper_history = completed_paper_history()
    rule_probabilities = learning_rule_probabilities(
        paper_history, LEARNING_RULES
    )

    parent_pool = (
        state.get("qualified_parents", [])
        + state.get("parents", [])
    )
    unique_parents = []
    seen_parent_models = set()
    for parent in parent_pool:
        identity = (
            tuple(parent["columns"]),
            tuple(
                program_key(program)
                for program in parent.get("programs", [])
            ),
            parent.get("learning_rule", "ridge"),
            round(math.log(parent["alpha"]), 3),
        )
        if identity not in seen_parent_models:
            seen_parent_models.add(identity)
            unique_parents.append(parent)
        if len(unique_parents) >= 8:
            break

    genomes = [
        (list(range(21)), 10., [], LEARNING_RULES[0]),
        (list(range(21)), 100., [], LEARNING_RULES[1 % len(LEARNING_RULES)]),
        (list(range(55)), 100., [], LEARNING_RULES[2 % len(LEARNING_RULES)])
    ]

    parent_budget = max(1, 8 - stagnation)
    mutation_count = 1 + stagnation // 3
    for parent in unique_parents[:parent_budget]:
        cols = set(parent["columns"])

        for _ in range(mutation_count):
            if cols and rng.random() < .5:
                cols.remove(int(rng.choice(sorted(cols))))
            available = [
                column for column in range(dimension)
                if column not in cols
            ]
            if available:
                cols.add(int(rng.choice(available)))

        learning_rule = parent.get("learning_rule", "ridge")
        if rng.random() < min(.8, .2 + .1 * stagnation):
            learning_rule = str(rng.choice(
                LEARNING_RULES,
                p=[rule_probabilities[rule] for rule in LEARNING_RULES]
            ))

        genomes.append((
            sorted(cols),
            float(np.clip(
                parent["alpha"]
                * np.exp(rng.normal(
                    0, .6 + .1 * stagnation
                )),
                1., 10000.
            )),
            list(parent.get("programs", [])),
            learning_rule
        ))

    while len(genomes) < 48:
        count = int(rng.integers(4, 33))

        cols = sorted(
            rng.choice(
                dimension,
                size=count,
                replace=False
            ).tolist()
        )

        alpha = float(
            10 ** rng.uniform(0, 4)
        )

        learning_rule = str(rng.choice(
            LEARNING_RULES,
            p=[rule_probabilities[rule] for rule in LEARNING_RULES]
        ))
        genomes.append((cols, alpha, [], learning_rule))

    program_sets = evolve_program_sets(
        unique_parents,
        rng,
        dimension,
        population=6,
        stagnation=stagnation,
    )
    symbols = [record[1] for record in panel["records"]]
    semantic_training = nonoverlapping_training_mask(
        panel["t"],
        symbols,
        train & np.any(panel["states"] >= 0, axis=1),
        MIN_LABEL_GAP_MS,
    )
    if not semantic_training.any():
        return None, state
    semantic_features = panel["X"][semantic_training]
    semantic_unique_sets = []
    seen_semantic_sets = set()
    for programs in program_sets:
        key = semantic_program_set_key(programs, semantic_features)
        if key in seen_semantic_sets:
            continue
        seen_semantic_sets.add(key)
        semantic_unique_sets.append(programs)
    program_sets = semantic_unique_sets

    for index, programs in enumerate(program_sets):
        count = int(rng.integers(8, 22))
        columns = sorted(
            rng.choice(
                dimension,
                size=count,
                replace=False
            ).tolist()
        )
        alpha = float(10 ** rng.uniform(0, 4))
        learning_rule = LEARNING_RULES[index % len(LEARNING_RULES)]
        genomes.append((
            columns, alpha, programs, learning_rule
        ))

    candidates = []
    qualified = []
    evaluated = 0

    for columns, alpha, programs, learning_rule in genomes:
        model = fit(
            panel, train, columns, alpha,
            programs, learning_rule
        )

        if model is None:
            continue

        scores = predict(panel, model)

        for threshold in (0., 1., 3., 5.):
            ma, _ = replay(
                panel, scores, dev_a, threshold
            )

            mb, _ = replay(
                panel, scores, dev_b, threshold
            )

            evaluated += 1

            # Prefer stable stressed net performance.
            # Zero-trade candidates do not qualify.
            fitness = (
                min(
                    ma["stress"]["40"],
                    mb["stress"]["40"]
                )
                - 2. * (
                    ma["unverifiable"]
                    + mb["unverifiable"]
                )
                - .25 * (
                    max(0, 6-ma["trades"])
                    + max(0, 6-mb["trades"])
                )
            )
            feedback_penalty = paper_penalty(
                model, threshold, paper_history
            )
            fitness -= feedback_penalty

            candidate = {
                "model": model,
                "threshold": threshold,
                "dev_a": ma,
                "dev_b": mb,
                "fitness": float(fitness),
                "paper_penalty": feedback_penalty
            }

            candidates.append(candidate)

            if (
                development_pass(ma)
                and development_pass(mb)
            ):
                qualified.append(candidate)

    candidates.sort(
        key=lambda c: c["fitness"],
        reverse=True
    )

    parents = []
    seen = set()

    for c in candidates:
        m = c["model"]
        key = (
            tuple(m["columns"]),
            tuple(program_key(program) for program in m["programs"]),
            m["learning_rule"],
            round(math.log(m["alpha"]), 3),
        )

        if key in seen:
            continue

        seen.add(key)

        parent = {
            "columns": m["columns"],
            "alpha": m["alpha"]
        }
        if m["programs"]:
            parent["programs"] = m["programs"]
        if m["learning_rule"] != "ridge":
            parent["learning_rule"] = m["learning_rule"]
        parents.append(parent)

        if len(parents) >= 8:
            break

    state.update({
        "generation": generation,
        "parents": parents,
        "stagnation_generations": max(
            0, generation - 1 - last_qualified_generation
        ),
    })

    print("GENERATION:", generation)
    print("POLICIES_EVALUATED:", evaluated)
    print("DEVELOPMENT_QUALIFIED:", len(qualified))
    print("STAGNATION_GENERATIONS:", state["stagnation_generations"])
    print("PROGRAM_SEMANTIC_DIVERSITY:", len(program_sets))
    print("LEARNING_RULE_ALLOCATION:", json.dumps(rule_probabilities))

    if candidates:
        best = candidates[0]

        print(
            "BEST_DEV_A:",
            json.dumps(best["dev_a"])
        )

        print(
            "BEST_DEV_B:",
            json.dumps(best["dev_b"])
        )

    if not qualified:
        promising = [
            c for c in candidates
            if c["dev_a"]["unverifiable"] == 0
            and c["dev_b"]["unverifiable"] == 0
            and c["dev_a"]["net_usd"] >= 0
            and c["dev_b"]["net_usd"] >= 0
            and (
                c["dev_a"]["net_usd"]
                + c["dev_b"]["net_usd"]
            ) > 0
            and (
                c["dev_a"]["trades"]
                + c["dev_b"]["trades"]
            ) > 0
        ]

        if not promising:
            return None, state

        winner = max(
            promising,
            key=lambda c: (
                c["fitness"],
                c["dev_a"]["net_usd"]
                + c["dev_b"]["net_usd"]
            )
        )

        winner["exploratory"] = True

        print("EXPLORATORY_CANDIDATE_SELECTED")
        print("DEVELOPMENT_NET:",
              winner["dev_a"]["net_usd"]
              + winner["dev_b"]["net_usd"])

        return winner, state

    qualified.sort(
        key=lambda c: c["fitness"],
        reverse=True
    )

    return qualified[0], state

def freeze(candidate):
    start = (
        (now() // STEP) + 2
    ) * STEP

    manifest = {
        "id": str(start),
        "start": start,
        "stop": start + (
            600000 if candidate.get("exploratory")
            else TEST
        ),
        "mode": (
            "exploratory"
            if candidate.get("exploratory")
            else "strict"
        ),
        "frozen_at": now(),
        "fingerprint": fingerprint(),
        "candidate": candidate
    }

    folder = ROOT / "reports" / manifest["id"]
    folder.mkdir(exist_ok=True)

    save(folder / "frozen.json", manifest)
    save(ACTIVE, manifest)

    print("PROGRAM_FROZEN:", manifest["id"])
    print("PAPER_MODE:", manifest["mode"])
    print("INDEPENDENT_PAPER_SECONDS:",
          (manifest["stop"]-manifest["start"])//1000)

def validate(m):
    if watermark() < m["stop"] - 1000:
        if now() < m["stop"] + 60000:
            print(
                "PAPER_REMAINING_SECONDS:",
                max(0, (m["stop"]-now())//1000)
            )
            return False

        report = {
            "status": "INVALID",
            "reason": "incomplete market capture"
        }

    elif fingerprint() != m["fingerprint"]:
        report = {
            "status": "INVALID",
            "reason": "trusted engine changed"
        }

    else:
        p = read_panel(
            m["start"],
            m["stop"] - TAIL
        )

        expected = len(range(
            m["start"],
            m["stop"] - TAIL,
            STEP
        ))

        coverage = (
            len(p["good_times"]) / expected
            if p is not None else 0.
        )

        if p is None or coverage < .98:
            report = {
                "status": "INVALID",
                "reason": "insufficient feature coverage",
                "coverage": coverage
            }

        else:
            c = m["candidate"]

            scores = predict(p, c["model"])

            metrics, ledger = replay(
                p,
                scores,
                np.ones(len(scores), dtype=bool),
                c["threshold"]
            )

            with closing(connect()) as db:
                verify_ledger(
                    db,
                    m["start"],
                    m["stop"],
                    ledger
                )

            counterfactual_thresholds = {}
            for threshold, (
                alternative_metrics, alternative_ledger
            ) in replay_counterfactual_thresholds(
                p, scores, c["threshold"]
            ).items():
                with closing(connect()) as db:
                    verify_ledger(
                        db,
                        m["start"],
                        m["stop"],
                        alternative_ledger,
                    )
                counterfactual_thresholds[str(threshold)] = (
                    alternative_metrics
                )

            base_pass = (
                metrics["trades"] >= 30
                and metrics["unverifiable"] == 0
                and metrics["net_usd"] > 0
            )

            stress_pass = all(
                v > 0
                for v in metrics["stress"].values()
            )

            report = {
                "status": (
                    "QUALIFIED"
                    if base_pass and stress_pass
                    else "REJECTED"
                ),
                "coverage": coverage,
                "base_cost_pass": base_pass,
                "stress_pass": stress_pass,
                "metrics": metrics,
                "counterfactual_thresholds": counterfactual_thresholds,
                "ledger": ledger
            }

    report["mode"] = m.get("mode", "strict")

    if report["mode"] == "exploratory":
        if "metrics" in report:
            if report["metrics"]["unverifiable"] == 0:
                report["status"] = "EXPLORATORY_COMPLETED"
            else:
                report["status"] = "INVALID"
                report["reason"] = "Unverifiable execution"

        report["base_cost_pass"] = None
        report["qualification_evaluated"] = False

    folder = ROOT / "reports" / m["id"]

    save(folder / "paper.json", report)

    state = load(STATE, {})

    if report["status"] in (
        "REJECTED", "EXPLORATORY_COMPLETED", "QUALIFIED"
    ):
        update_parent_feedback(state, m, report)

    if report["status"] == "EXPLORATORY_COMPLETED":
        print("EXPLORATORY_NET_USD:", report["metrics"]["net_usd"])
        print("EXPLORATORY_TRADES:", report["metrics"]["trades"])

    elif report["status"] == "QUALIFIED":
        save(
            ROOT / "qualified_latest.json",
            {"manifest": m, "report": report}
        )

    save(STATE, state)

    ACTIVE.unlink(missing_ok=True)

    print("\n===== PAPER FINAL =====")

    print(json.dumps({
        k: v for k, v in report.items()
        if k != "ledger"
    }, indent=2))

    cumulative_net = 0.
    cumulative_trades = 0
    cumulative_stress = {"40": 0., "60": 0., "80": 0.}
    segments = []
    last_stop = 0

    for path in sorted(
        (ROOT/"reports").glob("*/paper.json")
    ):
        try:
            r = load(path)
            frozen = load(path.parent/"frozen.json")

            if r.get("status") != "EXPLORATORY_COMPLETED":
                continue

            if not frozen or frozen["start"] < last_stop:
                continue

            metrics = r["metrics"]

            cumulative_net += metrics["net_usd"]
            cumulative_trades += metrics["trades"]

            for floor in cumulative_stress:
                cumulative_stress[floor] += metrics["stress"][floor]

            last_stop = frozen["stop"]

            segments.append({
                "id": frozen["id"],
                "net_usd": metrics["net_usd"],
                "trades": metrics["trades"]
            })

        except (OSError, ValueError, KeyError, TypeError):
            continue

    summary = {
        "completed_segments": len(segments),
        "completed_trades": cumulative_trades,
        "net_usd": cumulative_net,
        "stress": cumulative_stress,
        "segments": segments
    }

    save(ROOT/"DYNAMIC_PAPER_RESULT.json", summary)

    print("===== CUMULATIVE DYNAMIC PAPER =====")
    print("PAPER_SEGMENTS:", len(segments))
    print("PAPER_TRADES:", cumulative_trades)
    print("PAPER_NET_USD:", round(cumulative_net, 6))
    print("PAPER_STRESS:", cumulative_stress)

    return True

def selftest():
    x = np.arange(
        300, dtype=float
    ).reshape(100, 3)

    assert np.isfinite(x).all()

    example = {
        "net_usd": 1.,
        "mid_gross_usd": 10.,
        "entry_usd": 1000.
    }

    result = score_ledger(
        [example], 1, 0
    )

    assert result["net_usd"] == 1.
    assert result["trades"] == 1
    assert result["stress"]["80"] == 1.

    model = {"columns": [1, 4], "alpha": 10.}
    small_loss = {
        "columns": [1, 4],
        "alpha": 10.,
        "threshold": 3.,
        "metrics": {
            "trades": 2,
            "unverifiable": 0,
            "stress": {
                "40": -10.,
                "60": -15.,
                "80": -20.
            }
        }
    }
    assert math.isclose(
        paper_penalty(model, 3., [small_loss]),
        20. * 2 / 22
    )

    established_loss = {
        **small_loss,
        "metrics": {
            "trades": 10,
            "unverifiable": 0,
            "stress": {
                "40": -20.,
                "60": -30.,
                "80": -40.
            }
        }
    }
    assert math.isclose(
        paper_penalty(model, 3., [established_loss]),
        40. * 10 / 30
    )
    assert paper_penalty(model, 1., [established_loss]) == 0.
    assert math.isclose(
        paper_penalty(
            {"columns": [1, 4, 5], "alpha": 10.},
            3., [established_loss]
        ),
        40. * 10 / 30 * 2 / 3
    )
    assert paper_penalty(
        {"columns": [2, 5, 7], "alpha": 10.},
        3., [established_loss]
    ) == 0.

    manifest = {
        "candidate": {
            "model": model
        }
    }
    state = {
        "parents": [
            {"columns": [1, 4], "alpha": 10.},
            {"columns": [2], "alpha": 100.}
        ]
    }
    update_parent_feedback(
        state, manifest,
        {"status": "EXPLORATORY_COMPLETED"}
    )
    assert state["parents"] == [
        {"columns": [2], "alpha": 100.}
    ]

    update_parent_feedback(
        state, manifest,
        {"status": "QUALIFIED"}
    )
    assert state["parents"][0] == {
        "columns": [1, 4], "alpha": 10.
    }

    with closing(connect()) as db:
        tables = {
            r[0] for r in db.execute(
                "SELECT name FROM sqlite_master"
            )
        }

        assert {"frames", "features"} <= tables

    print("PRECHECK: PASS")
    print("READ_ONLY_DATABASE: PASS")
    print("HORIZON_SECONDS:", HORIZON)

if "--check" in sys.argv:
    selftest()
    sys.exit(0)

selftest()

print("\n===== ARGON EXECUTABLE EDGE =====")
print("LLM_REQUESTS: 0")
print("REAL_ORDERS: DISABLED")
print("DIRECT_NET_TARGET: ENABLED")
print("LONG_SHORT_SEPARATE: ENABLED")
print("EXECUTABLE_DEPTH: ENABLED")
print("FUTURE_VALIDATION: ENABLED")
print("PAPER_MINIMUM_TRADES: 30")

while True:
    try:
        active = load(ACTIVE)

        if active:
            validate(active)
            time.sleep(15)
            continue

        latest = watermark()

        if not latest or now()-latest > 10000:
            print("LIVE_DATA_STALE")
            time.sleep(30)
            continue

        state = load(STATE, {})

        if latest < state.get(
            "last_research", 0
        ) + 600000:
            print("AWAITING_NEW_MARKET_REGIME")
            time.sleep(30)
            continue

        panel = read_panel(
            latest - 2*86400000,
            latest - TAIL,
            limit=1440
        )

        if panel is None:
            print("NO_EXECUTABLE_DATA")
            time.sleep(30)
            continue

        opportunity(panel)

        candidate, state = search(
            panel, state
        )

        state["last_research"] = latest
        save(STATE, state)

        if candidate is not None:
            freeze(candidate)
        else:
            print(
                "NO_VERIFIED_DEVELOPMENT_EDGE"
            )

        time.sleep(15)

    except KeyboardInterrupt:
        break

    except Exception:
        traceback.print_exc()
        time.sleep(60)
