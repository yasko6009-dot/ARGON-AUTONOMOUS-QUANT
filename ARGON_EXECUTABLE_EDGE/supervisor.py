#!/usr/bin/env python3
"""Local watchdog and persistent, data-free paper-result journal."""

import fcntl
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine.py"
ENGINE_PYTHON = Path(os.environ.get(
    "ARGON_ENGINE_PYTHON",
    str(Path.home() / "ARGON_AUTONOMOUS_RD/.venv/bin/python")
))
ACTIVE = ROOT / "active.json"
REPORTS = ROOT / "reports"
MEMORY = ROOT / "research_memory.json"
LOCK = ROOT / ".supervisor.lock"
MAINTENANCE = ROOT / ".research-maintenance"
POLL_SECONDS = 10
CHECK_TIMEOUT = 180
PAPER_STATUSES = {
    "EXPLORATORY_COMPLETED",
    "REJECTED",
    "QUALIFIED"
}
COST_FIELDS = (
    "mid_gross_usd",
    "gross_usd",
    "spread_usd",
    "slippage_usd",
    "fees_usd",
    "funding_usd"
)

shutdown_requested = False


def load_json(path, default=None):
    if not path.exists():
        return default
    with path.open() as stream:
        return json.load(stream)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def summarize_report(report_id, manifest, report):
    metrics = report["metrics"]
    ledger = report.get("ledger", [])
    costs = {
        key: float(sum(
            float(trade.get(key, 0.) or 0.)
            for trade in ledger
        ))
        for key in COST_FIELDS
    }
    stress = {
        str(key): float(value)
        for key, value in metrics["stress"].items()
    }
    diagnostics = []
    trades = int(metrics["trades"])
    net = float(metrics["net_usd"])

    if trades < 30:
        diagnostics.append("insufficient_sample_for_strict_validation")
    if net <= 0:
        diagnostics.append("nonpositive_net_after_recorded_execution_costs")
    if any(stress.get(floor, 0.) <= 0 for floor in ("40", "60", "80")):
        diagnostics.append("failed_one_or_more_cost_stress_floors")
    if int(metrics.get("unverifiable", 0)) > 0:
        diagnostics.append("unverifiable_execution")
    if costs["gross_usd"] <= 0:
        diagnostics.append("nonpositive_realized_gross_pnl")
    elif net <= 0:
        diagnostics.append("realized_costs_exceeded_gross_pnl")
    if not diagnostics:
        diagnostics.append("passed_report_level_checks")

    candidate = manifest["candidate"]
    signature = json.dumps({
        "columns": candidate["model"]["columns"],
        "alpha": candidate["model"]["alpha"],
        "threshold": candidate["threshold"],
        "programs": candidate["model"].get("programs", []),
        "learning_rule": candidate["model"].get(
            "learning_rule", "ridge"
        ),
    }, sort_keys=True, separators=(",", ":"))

    return {
        "id": str(report_id),
        "start": int(manifest["start"]),
        "stop": int(manifest["stop"]),
        "mode": manifest.get("mode", "strict"),
        "status": report["status"],
        "model_signature": hashlib.sha256(
            signature.encode()
        ).hexdigest(),
        "trades": trades,
        "attempted": int(metrics.get("attempted", 0)),
        "unverifiable": int(metrics.get("unverifiable", 0)),
        "net_usd": net,
        "profit_factor": metrics.get("profit_factor"),
        "stress_usd": stress,
        "cost_components_usd": costs,
        "diagnostics": diagnostics
    }


def completed_reports():
    results = []
    last_stop = 0

    for path in sorted(REPORTS.glob("*/paper.json")):
        try:
            report = load_json(path)
            manifest = load_json(path.parent / "frozen.json")
            if (
                not manifest
                or report.get("status") not in PAPER_STATUSES
                or "metrics" not in report
                or int(manifest["start"]) < last_stop
            ):
                continue

            results.append(summarize_report(
                path.parent.name, manifest, report
            ))
            last_stop = int(manifest["stop"])

        except (OSError, ValueError, KeyError, TypeError):
            logging.exception("Could not summarize %s", path)

    return results


def build_memory(segments):
    qualified = [
        item for item in segments
        if item["status"] == "QUALIFIED"
        and item["trades"] >= 30
        and item["unverifiable"] == 0
        and item["net_usd"] > 0
        and all(
            item["stress_usd"].get(floor, 0.) > 0
            for floor in ("40", "60", "80")
        )
    ]

    return {
        "completed_forward_tests": len(segments),
        "completed_trades": sum(item["trades"] for item in segments),
        "net_usd": float(sum(item["net_usd"] for item in segments)),
        "qualified_forward_tests": len(qualified),
        "reproducibly_profitable": len(qualified) >= 2,
        "reproducibility_rule": (
            "at least two independent qualified forward tests"
        )
    }


def refresh_memory():
    previous = load_json(MEMORY, {})
    by_id = {
        item["id"]: item
        for item in previous.get("segments", [])
        if isinstance(item, dict) and "id" in item
    }
    by_id.update({
        item["id"]: item for item in completed_reports()
    })
    segments = sorted(
        by_id.values(),
        key=lambda item: (item["start"], item["id"])
    )
    updated = {
        "version": 1,
        "summary": build_memory(segments),
        "segments": segments
    }

    changed = (
        updated["version"] != previous.get("version")
        or updated["summary"] != previous.get("summary")
        or updated["segments"] != previous.get("segments")
    )
    if changed:
        updated["updated_at_ms"] = time.time_ns() // 1_000_000
        write_json(MEMORY, updated)
        logging.info(
            "Research memory refreshed: tests=%d trades=%d net_usd=%.6f",
            updated["summary"]["completed_forward_tests"],
            updated["summary"]["completed_trades"],
            updated["summary"]["net_usd"]
        )
    elif "updated_at_ms" in previous:
        updated["updated_at_ms"] = previous["updated_at_ms"]

    return updated


def find_engine_pids():
    expected = os.fsencode(str(ENGINE))
    found = []

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if expected in arguments:
            found.append(pid)

    return sorted(found)


def run_checks():
    commands = [
        [str(ENGINE_PYTHON), "-m", "unittest", "discover", "-s", "tests"],
        [
            str(ENGINE_PYTHON), "-m", "py_compile",
            "engine.py", "supervisor.py", "program_evolution.py"
        ],
        [str(ENGINE_PYTHON), "engine.py", "--check"]
    ]

    for command in commands:
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=CHECK_TIMEOUT,
                check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logging.error("Validation could not run %s: %s", command, exc)
            return False

        if result.returncode:
            logging.error(
                "Validation failed (%s): %s",
                result.returncode,
                (result.stderr or result.stdout)[-2000:]
            )
            return False

    logging.info("Regression, syntax, and read-only project checks passed")
    return True


def launch_engine():
    if not ENGINE_PYTHON.is_file():
        logging.error("Configured engine interpreter is missing: %s", ENGINE_PYTHON)
        return False

    process = subprocess.Popen(
        [str(ENGINE_PYTHON), "-u", str(ENGINE)],
        cwd=ROOT,
        start_new_session=True
    )
    logging.info("Started paper engine pid=%d", process.pid)
    return True


def request_shutdown(signum, _frame):
    global shutdown_requested
    shutdown_requested = True
    logging.warning("Shutdown requested (signal %d); protecting active paper test", signum)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    with LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logging.error("Another local supervisor already owns the lock")
            return 2

        logging.info("Local ARGON supervisor started; cloud resources are disabled")
        backoff = POLL_SECONDS

        while True:
            refresh_memory()
            pids = find_engine_pids()

            if shutdown_requested:
                if ACTIVE.exists():
                    if not pids and run_checks():
                        launch_engine()
                    logging.info("Waiting for active paper window to close")
                    time.sleep(POLL_SECONDS)
                    continue

                if pids:
                    for pid in pids:
                        subprocess.run(
                            ["kill", "-TERM", str(pid)],
                            check=False,
                            capture_output=True
                        )
                    time.sleep(1)
                    if ACTIVE.exists():
                        continue
                    if find_engine_pids():
                        time.sleep(POLL_SECONDS)
                        continue

                logging.info("Supervisor stopped with no active paper validation")
                return 0

            if MAINTENANCE.exists():
                if ACTIVE.exists():
                    if not pids and run_checks():
                        launch_engine()
                    time.sleep(POLL_SECONDS)
                    continue
                if pids:
                    for pid in pids:
                        subprocess.run(
                            ["kill", "-TERM", str(pid)],
                            check=False,
                            capture_output=True
                        )
                    time.sleep(1)
                    if ACTIVE.exists() or find_engine_pids():
                        time.sleep(POLL_SECONDS)
                        continue
                logging.info(
                    "Research maintenance hold is active; paper engine is paused"
                )
                time.sleep(POLL_SECONDS)
                continue

            if len(pids) > 1:
                logging.error(
                    "Multiple paper engines found; will not start another: %s",
                    pids
                )
                time.sleep(POLL_SECONDS)
                continue

            if pids:
                backoff = POLL_SECONDS
                time.sleep(POLL_SECONDS)
                continue

            if run_checks() and launch_engine():
                backoff = POLL_SECONDS
                time.sleep(POLL_SECONDS)
                continue

            logging.warning("Paper engine remains paused; retrying in %ds", backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)


if __name__ == "__main__":
    sys.exit(main())
