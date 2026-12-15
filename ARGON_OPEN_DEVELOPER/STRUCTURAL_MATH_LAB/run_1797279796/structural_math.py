import os
import re
import json
import sqlite3
from collections import Counter
from pathlib import Path

OPERATORS = {
    "=": "EQ",
    "<": "LT",
    ">": "GT",
    "<=": "LE",
    ">=": "GE",
    "≤": "LE",
    "≥": "GE",
    "≠": "NE",
    r"\le": "LE",
    r"\leq": "LE",
    r"\ge": "GE",
    r"\geq": "GE",
    r"\neq": "NE",
    r"\ne": "NE",
}

TOKEN = re.compile(
    r"\\[A-Za-z]+|\\.|<=|>=|[=<>≤≥≠,(){}\[\]]|."
)

PAIRS = {")": "(", "]": "[", "}": "{"}


def parse_structure(source):
    text = source.strip()
    stack = []
    groups = []
    operands = []
    operators = []
    start = 0

    def finish_group(end):
        value = text[start:end].strip()

        if not value:
            raise ValueError("MISSING_OPERAND")

        operands.append(value)

        if not operators:
            raise ValueError("UNRESOLVED_GROUP")

        groups.append({
            "operands": operands.copy(),
            "operators": operators.copy(),
        })

        operands.clear()
        operators.clear()

    try:
        for match in TOKEN.finditer(text):
            token = match.group()

            if token in (
                r"\begin", r"\end",
                r"\{", r"\}", r"\mid", "|"
            ):
                raise ValueError("RICH_LAYOUT_REQUIRED")

            if token in "([{":
                stack.append(token)
                continue

            if token in PAIRS:
                if not stack or stack.pop() != PAIRS[token]:
                    raise ValueError("UNBALANCED_LAYOUT")
                continue

            if stack:
                continue

            if token in OPERATORS:
                value = text[start:match.start()].strip()

                if not value:
                    raise ValueError("MISSING_OPERAND")

                operands.append(value)
                operators.append(OPERATORS[token])
                start = match.end()

            elif token == ",":
                finish_group(match.start())
                start = match.end()

        if stack:
            raise ValueError("UNBALANCED_LAYOUT")

        finish_group(len(text))

        if len(groups) > 1:
            kind = "RELATION_GROUP"
        elif len(groups[0]["operators"]) > 1:
            kind = "RELATION_CHAIN"
        else:
            kind = "SINGLE_RELATION"

        return {
            "status": "STRUCTURAL_CANDIDATE",
            "kind": kind,
            "groups": groups,
            "source": source,
            "ellipsis_present": bool(re.search(
                r"\\(?:cdots|ldots|dots)\b"
                r"|(?:\\cdot\s*){3}|\.{3}|…",
                text
            )),
            "scientifically_verified": False,
            "executable": False,
        }

    except ValueError as exc:
        return {
            "status": "UNRESOLVED",
            "reason": str(exc),
            "source": source,
        }


def self_test():
    result = parse_structure("a = b = c")

    assert result["kind"] == "RELATION_CHAIN"
    assert result["groups"][0]["operands"] == [
        "a", "b", "c"
    ]

    result = parse_structure(r"1 < j \leq q")

    assert result["groups"][0]["operators"] == [
        "LT", "LE"
    ]

    result = parse_structure(
        r"E[x] = \alpha, \mathrm{Cov}[x] = \Sigma"
    )

    assert result["kind"] == "RELATION_GROUP"

    result = parse_structure(
        r"p_1 = wx = (x_1 + \cdots + x_m)"
    )

    assert result["ellipsis_present"]

    for broken in [
        "= x",
        "a =",
        "a = (b + c",
        "i = 1, ..., N",
        "a = = b",
    ]:
        assert (
            parse_structure(broken)["status"]
            == "UNRESOLVED"
        )

    print("STRUCTURAL_SELF_TEST: PASS")


def main():
    self_test()

    db = Path(os.environ["ARGON_DB"]).resolve()

    conn = sqlite3.connect(
        db.as_uri() + "?mode=ro",
        uri=True
    )

    conn.execute("PRAGMA query_only=ON")

    counts = Counter()
    by_cause = Counter()

    rows = conn.execute("""
        SELECT equation_id,
               failure_cause,
               source_text,
               latex
        FROM equations
        WHERE is_current=1
          AND failure_cause IS NOT NULL
        ORDER BY equation_id
    """)

    with open(
        "STRUCTURAL_CANDIDATES.jsonl",
        "w",
        encoding="utf-8"
    ) as output:

        for eid, cause, raw, latex in rows:
            text = latex or raw or ""

            result = parse_structure(text)

            result.update({
                "equation_id": eid,
                "failure_cause": cause,
                "original_source_text": raw,
            })

            counts["SCANNED"] += 1

            if result["status"] == "STRUCTURAL_CANDIDATE":
                counts[result["kind"]] += 1
                by_cause[cause] += 1

                if result["ellipsis_present"]:
                    counts["ELLIPSIS_PRESENT"] += 1

                output.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

            else:
                counts["UNRESOLVED"] += 1
                counts[result["reason"]] += 1

            if counts["SCANNED"] % 1000 == 0:
                print(
                    "PROGRESS:", counts["SCANNED"],
                    flush=True
                )

    conn.close()

    report = {
        "counts": dict(counts),
        "structural_candidates_by_failure": dict(by_cause),
        "new_scientifically_verified": 0,
        "production_database_modified": False,
    }

    Path("STRUCTURAL_REPORT.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        )
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
