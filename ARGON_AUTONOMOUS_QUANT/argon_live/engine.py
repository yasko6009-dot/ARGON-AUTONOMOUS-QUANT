from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from .config import ROOT, Settings
from .dreamcoder import DreamCoderService
from .formal import equivalent, verify
from .julia import JuliaWorker
from .market import (
    Book,
    Event,
    Instrument,
    MarketFeed,
    MarketState,
    Trade,
    fetch_funding,
    load_instruments,
)
from .paper import PaperBroker, roundtrip
from .programs import (
    InvalidProgram,
    Program,
    from_julia_expression,
    parse_program,
)


class FundingCache:
    def __init__(self) -> None:
        self.values: dict[str, tuple[float, int, float]] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.semaphore = asyncio.Semaphore(3)
        self.next_request = 0.0
        self.request_lock = asyncio.Lock()
        self.failures = 0
        self.retry_after: dict[str, float] = {}

    def get(self, symbol: str) -> tuple[float, int] | None:
        cached = self.values.get(symbol)
        if cached is None:
            return None
        rate, next_ms, refreshed = cached
        now_ms = time.time() * 1000.0
        if now_ms > next_ms + 60_000 and time.monotonic() - refreshed > 30:
            return None
        return rate, next_ms

    def ensure(self, settings: Settings, symbol: str) -> None:
        current = self.values.get(symbol)
        if current is not None:
            _, next_ms, refreshed = current
            if (
                time.time() * 1000.0 < next_ms - 120_000
                or time.monotonic() - refreshed < 60
            ):
                return
        if time.monotonic() < self.retry_after.get(symbol, 0.0):
            return
        if symbol not in self.tasks or self.tasks[symbol].done():
            task = asyncio.create_task(self._refresh(settings, symbol))
            self.tasks[symbol] = task

    async def _refresh(self, settings: Settings, symbol: str) -> None:
        async with self.semaphore:
            async with self.request_lock:
                delay = max(0.0, self.next_request - time.monotonic())
                self.next_request = time.monotonic() + 0.12
            if delay:
                await asyncio.sleep(delay)
            try:
                rate, next_ms = await asyncio.to_thread(
                    fetch_funding,
                    settings,
                    symbol,
                )
                self.values[symbol] = (rate, next_ms, time.monotonic())
            except Exception as error:
                self.failures += 1
                self.retry_after[symbol] = time.monotonic() + 30.0
                print(
                    json.dumps(
                        {
                            "event": "funding_refresh_error",
                            "symbol": symbol,
                            "error": str(error),
                        }
                    ),
                    flush=True,
                )


class LiveEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.output_dir: Path | None = None
        self.instruments: dict[str, Instrument] = {}
        self.states: dict[str, MarketState] = {}
        self.latest_books: dict[str, Book] = {}
        self.pending: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self.pending_count = 0
        self.labels: deque[dict[str, Any]] = deque(
            maxlen=settings.max_labels_in_memory
        )
        self.total_labels = 0
        self.funding = FundingCache()
        self.paper: PaperBroker | None = None
        self.feed: MarketFeed | None = None
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=50_000)
        self.dream = DreamCoderService(
            settings.state_dir,
            settings.max_candidates,
        )
        self.julia = JuliaWorker()
        self.programs: dict[str, Program] = {}
        self.program_sources: dict[str, str] = {}
        self.active_program: Program
        self.active_threshold = 0.0
        self.active_strategy_id = "PILOT_MICROPRICE"
        self.active_origin = "PILOT_UNVALIDATED"
        self.active_epoch = 0
        self.lock_until = 0.0
        self.verification = {
            "attempted": 0,
            "accepted": 0,
            "rejected": 0,
            "equivalent": 0,
            "queries": 0,
            "failures": 0,
        }
        self.julia_metrics: dict[str, Any] = {"status": "STARTING"}
        self.selection_history: list[dict[str, Any]] = []
        self.julia_equations = 0
        self.julia_searches = 0
        self.last_train_label_count = 0
        self.last_select_label_count = 0
        self.research_lock = asyncio.Lock()
        self.background: set[asyncio.Task[Any]] = set()
        self.timestamp_rejections = 0
        self.stale_rejections = 0
        self.host_pause_count = 0
        self._stop = asyncio.Event()
        self._last_event_monotonic = time.monotonic()
        self._last_report = 0.0
        self._started = time.time()
        self._last_evolution_count = 0
        self._last_label_compaction_count = 0

    async def run(self) -> None:
        self.settings.validate()
        self.settings.state_dir.mkdir(parents=True, exist_ok=True)
        self.settings.run_dir.mkdir(parents=True, exist_ok=True)
        self._restore_matured_labels()
        self._restore_selection_history()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        self.output_dir = self.settings.run_dir / stamp
        self.output_dir.mkdir()
        self.paper = None
        self.active_program = parse_program("(lambda (microprice $0))")
        pilot = verify(self.active_program)
        if not pilot.accepted:
            raise RuntimeError(f"Fixed diagnostic pilot failed formal checks: {pilot}")
        self.programs[self.active_program.identifier] = self.active_program
        self.program_sources[self.active_program.identifier] = self.active_program.source
        self.verification["attempted"] += 1
        self.verification["accepted"] += 1
        self.verification["queries"] += pilot.solver_queries
        self._restore_strategy()

        self.instruments = await asyncio.to_thread(load_instruments, self.settings)
        self.states = {
            symbol: MarketState(instrument)
            for symbol, instrument in self.instruments.items()
        }
        self.paper = PaperBroker(
            self.settings,
            self.instruments,
            self.output_dir,
        )
        self.feed = MarketFeed(self.settings, self.instruments, self.queue)
        await self.feed.start()

        julia_task = asyncio.create_task(self._start_julia(), name="julia-startup")
        dream_task = asyncio.create_task(self._start_dreamcoder(), name="dreamcoder-startup")
        self.background.update((julia_task, dream_task))
        julia_task.add_done_callback(self.background.discard)
        dream_task.add_done_callback(self.background.discard)

        print(
            json.dumps(
                {
                    "event": "argon_live_started",
                    "mode": "PUBLIC_LIVE_PAPER_ONLY",
                    "markets": len(self.instruments),
                    "horizon_seconds": self.settings.horizon_seconds,
                    "max_positions": self.settings.max_positions,
                    "notional_usdt": self.settings.notional_usdt,
                    "strategy": self.active_strategy_id,
                    "real_orders": 0,
                }
            ),
            flush=True,
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except NotImplementedError:
                pass

        try:
            while not self._stop.is_set():
                try:
                    event = await asyncio.wait_for(self.queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    self._report_if_due()
                    continue
                now = time.monotonic()
                if now - self._last_event_monotonic > 10:
                    self.host_pause_count += 1
                    print(
                        json.dumps(
                            {
                                "event": "host_pause_or_feed_gap",
                                "gap_seconds": round(now - self._last_event_monotonic, 3),
                            }
                        ),
                        flush=True,
                    )
                self._last_event_monotonic = now
                if isinstance(event.value, Trade):
                    self.states[event.value.symbol].on_trade(event.value)
                    continue
                self._on_book(event.value)
                self._report_if_due()
        finally:
            await self.shutdown()

    async def _start_julia(self) -> None:
        try:
            await self.julia.start()
            self.julia_metrics = {
                "status": "READY",
                "threads": self.julia.thread_count,
                "optimizations": 0,
            }
        except Exception as error:
            self.julia_metrics = {"status": "FAILED", "error": str(error)}
            print(
                json.dumps({"event": "julia_startup_failed", "error": str(error)}),
                flush=True,
            )

    async def _start_dreamcoder(self) -> None:
        try:
            await self.dream.start()
            await self._register_candidates(self.dream.programs)
        except Exception as error:
            print(
                json.dumps({"event": "dreamcoder_startup_failed", "error": str(error)}),
                flush=True,
            )

    def _on_book(self, book: Book) -> None:
        assert self.paper is not None
        state = self.states[book.symbol]
        previous = self.latest_books.get(book.symbol)
        if previous is not None and book.exchange_ts_ms <= previous.exchange_ts_ms:
            self.timestamp_rejections += 1
            return
        age = time.time() - book.exchange_ts_ms / 1000.0
        if age < -1.0 or age > self.settings.max_book_age_seconds:
            self.stale_rejections += 1
            return
        self.latest_books[book.symbol] = book
        self.funding.ensure(self.settings, book.symbol)
        features = state.features(book)
        matrix = features.reshape(1, -1)
        try:
            score = float(self.active_program.evaluate(matrix)[0])
        except (ValueError, FloatingPointError):
            score = 0.0
        self.paper.on_book(
            book,
            self.active_strategy_id,
            score,
            self.active_threshold,
            self._regime(float(features[8])),
        )
        self._resolve_labels(book)
        if (
            features[9] >= 100.0
            and book.exchange_ts_ms - state.last_sample_ts_ms
            >= self.settings.sample_interval_seconds * 1000.0
        ):
            self._add_pending_sample(book, features, state)
        self._maybe_research()

    def _add_pending_sample(
        self,
        book: Book,
        features: np.ndarray,
        state: MarketState,
    ) -> None:
        if self.pending_count >= self.settings.max_pending_samples:
            return
        funding = self.funding.get(book.symbol)
        if funding is None:
            return
        rate, next_ms = funding
        row = {
            "symbol": book.symbol,
            "ts": book.exchange_ts_ms / 1000.0,
            "features": features.tolist(),
            "entry_book": book,
            "funding_rate": rate,
            "next_funding_ms": next_ms,
            "ofi": state.ofi,
            "ofi_normalized": state.ofi_normalized,
            "trade_imbalance": state.trade_imbalance,
        }
        self.pending[book.symbol].append(row)
        self.pending_count += 1
        state.last_sample_ts_ms = book.exchange_ts_ms

    def _resolve_labels(self, book: Book) -> None:
        queue = self.pending[book.symbol]
        while queue and queue[0]["entry_book"].exchange_ts_ms + (
            self.settings.horizon_seconds * 1000
        ) <= book.exchange_ts_ms:
            sample = queue.popleft()
            self.pending_count -= 1
            instrument = self.instruments[book.symbol]
            entry: Book = sample["entry_book"]
            quantity = instrument.contracts_for_notional(
                self.settings.notional_usdt,
                entry.mid,
            )
            if quantity <= 0:
                continue
            long = roundtrip(
                self.settings,
                instrument,
                entry,
                book,
                1,
                quantity,
                sample["funding_rate"],
                sample["next_funding_ms"],
            )
            short = roundtrip(
                self.settings,
                instrument,
                entry,
                book,
                -1,
                quantity,
                sample["funding_rate"],
                sample["next_funding_ms"],
            )
            if long is None or short is None:
                continue
            notional = max(
                1e-12,
                instrument.notional(quantity, entry.mid),
            )
            directional = (
                instrument.pnl(1, quantity, entry.mid, book.mid)
                / notional
                * 10_000.0
            )
            label = {
                "symbol": book.symbol,
                "ts": sample["ts"],
                "resolved_ts": book.exchange_ts_ms / 1000.0,
                "features": sample["features"],
                "long_base_bps": long["base_net_usdt"] / notional * 10_000.0,
                "short_base_bps": short["base_net_usdt"] / notional * 10_000.0,
                "long_stress_bps": long["stress_net_usdt"] / notional * 10_000.0,
                "short_stress_bps": short["stress_net_usdt"] / notional * 10_000.0,
                "directional_bps": directional,
                "ofi": sample["ofi"],
                "ofi_normalized": sample["ofi_normalized"],
                "trade_imbalance": sample["trade_imbalance"],
                "funding_rate": sample["funding_rate"],
                "funding_crossed": entry.exchange_ts_ms
                < sample["next_funding_ms"]
                <= book.exchange_ts_ms,
                "late_exit_seconds": max(
                    0.0,
                    (
                        book.exchange_ts_ms
                        - entry.exchange_ts_ms
                        - self.settings.horizon_seconds * 1000
                    )
                    / 1000.0,
                ),
            }
            self.labels.append(label)
            self.total_labels += 1
            self._append_jsonl("matured_labels.jsonl", label)
            assert self.output_dir is not None
            with (self.output_dir / "labels.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(label, separators=(",", ":")) + "\n")
            compact_interval = max(
                1_000,
                self.settings.max_labels_in_memory // 10,
            )
            if (
                self.total_labels > self.settings.max_labels_in_memory
                and self.total_labels - self._last_label_compaction_count
                >= compact_interval
            ):
                self._compact_matured_labels()

    def _maybe_research(self) -> None:
        count = self.total_labels
        if count < self.settings.min_labels_for_selection:
            return
        first_cycle = self.last_select_label_count == 0
        due = count - self.last_select_label_count >= self.settings.train_every_labels
        if not first_cycle and not due:
            return
        if self.research_lock.locked():
            return
        task = asyncio.create_task(self._research_cycle(), name="research-cycle")
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    async def _research_cycle(self) -> None:
        async with self.research_lock:
            all_rows = list(self.labels)
            if len(all_rows) < self.settings.min_labels_for_selection:
                return
            self.last_select_label_count = self.total_labels
            if self.julia.process is None or self.julia.process.returncode is not None:
                self.julia_metrics = {"status": "UNAVAILABLE"}
                return

            rows = self._selection_sample(all_rows)
            if (
                len(rows) >= 300
                and self.total_labels - self._last_evolution_count >= 300
            ):
                await self._julia_discover(rows)

            training_due = (
                self.dream.process is not None
                and len(all_rows) >= 90
                and (
                    self.last_train_label_count == 0
                    or self.total_labels - self.last_train_label_count
                    >= self.settings.train_every_labels
                )
            )
            if training_due:
                self.last_train_label_count = self.total_labels
                discovered = await self.dream.train(all_rows[-12_000:])
                await self._register_candidates(discovered)

            candidates = []
            matrix = np.asarray([row["features"] for row in rows], dtype=np.float64)
            for identifier, program in self.programs.items():
                try:
                    predictions = program.evaluate(matrix)
                except (ValueError, FloatingPointError):
                    continue
                candidates.append(
                    {
                        "id": identifier,
                        "predictions": predictions.tolist(),
                    }
                )
            if not candidates:
                self.julia_metrics = {"status": "NO_FORMALLY_VERIFIED_PROGRAMS"}
                return
            result = await self.julia.request(
                {
                    "kind": "select",
                    "rows": rows,
                    "candidates": candidates,
                },
                timeout=180,
            )
            self.julia_metrics = result | {
                "optimizations": int(self.julia_metrics.get("optimizations", 0)) + 1,
            }
            record = {
                "timestamp": time.time(),
                "result": result,
                "candidate_count": len(candidates),
                "labels_used": len(rows),
                "promoted": False,
            }
            if result.get("status") == "SELECTED":
                champion = result["champion"]
                candidate = self.programs.get(champion["id"])
                if candidate is None:
                    raise RuntimeError("Julia selected a program absent from the verified library")
                now = time.monotonic()
                if self.active_origin == "PILOT_UNVALIDATED" or now >= self.lock_until:
                    self.active_epoch += 1
                    self.active_program = candidate
                    self.active_threshold = float(champion["threshold"])
                    self.active_strategy_id = (
                        f"JULIA_DREAMCODER_{self.active_epoch}_{candidate.identifier[:16]}"
                    )
                    self.active_origin = "FORMALLY_VERIFIED_ADAPTIVE"
                    self.lock_until = now + self.settings.lock_seconds
                    self._persist_strategy()
                    record["promoted"] = True
                    record["strategy"] = self.active_strategy_id
                    print(
                        json.dumps(
                            {
                                "event": "strategy_promoted",
                                "strategy": self.active_strategy_id,
                                "threshold": self.active_threshold,
                                "training_validation": champion["validation"],
                                "forward_test_started": time.time(),
                            }
                        ),
                        flush=True,
                    )
            self.selection_history.append(record)
            self._append_jsonl("model_selection.jsonl", record)

    @staticmethod
    def _selection_sample(
        rows: list[dict[str, Any]],
        limit: int = 5_000,
    ) -> list[dict[str, Any]]:
        ordered = sorted(rows, key=lambda row: (row["ts"], row["symbol"]))
        if len(ordered) <= limit:
            return ordered
        stride = math.ceil(len(ordered) / limit)
        sample = ordered[::stride]
        if sample[-1] is not ordered[-1]:
            sample.append(ordered[-1])
        return sample

    @staticmethod
    def _regime(volatility_bps: float) -> str:
        if volatility_bps < 1.0:
            return "LOW_VOL"
        if volatility_bps < 10.0:
            return "MID_VOL"
        return "HIGH_VOL"

    async def _julia_discover(self, rows: list[dict[str, Any]]) -> None:
        self._last_evolution_count = self.total_labels
        try:
            result = await self.julia.request(
                {"kind": "evolve", "rows": rows},
                timeout=180,
            )
        except Exception as error:
            print(
                json.dumps({"event": "julia_symbolic_search_failed", "error": str(error)}),
                flush=True,
            )
            return
        self.julia_searches += 1
        equations = result.get("equations", [])
        translated = [
            program
            for expression in equations
            if (program := from_julia_expression(expression)) is not None
        ]
        if translated:
            await self._register_candidates(translated)
        verified_translated = []
        for source in translated:
            try:
                program = parse_program(source)
            except InvalidProgram:
                continue
            if program.identifier in self.programs:
                verified_translated.append(source)
        if verified_translated:
            self.julia_equations += len(verified_translated)
            self.dream.add_library(verified_translated)
        self._append_jsonl(
            "julia_equations.jsonl",
            {
                "timestamp": time.time(),
                "result": result,
                "translated_candidates": translated,
                "cvc5_verified_for_dreamcoder": verified_translated,
            },
        )

    async def _register_candidates(self, sources: list[str]) -> None:
        for source in sources:
            self.verification["attempted"] += 1
            try:
                program = parse_program(source)
                formal = await asyncio.to_thread(verify, program)
                self.verification["queries"] += formal.solver_queries
                if not formal.accepted:
                    self.verification["rejected"] += 1
                    continue
                existing = self.programs.get(program.identifier)
                if existing is not None:
                    if equivalent(existing, program):
                        self.verification["equivalent"] += 1
                        continue
                    raise RuntimeError(
                        "Canonical program collision failed cvc5 equivalence check"
                    )
                if len(self.programs) >= self.settings.max_candidates:
                    break
                self.programs[program.identifier] = program
                self.program_sources[program.identifier] = source
                self.verification["accepted"] += 1
            except InvalidProgram:
                self.verification["rejected"] += 1
            except Exception as error:
                self.verification["rejected"] += 1
                self.verification["failures"] += 1
                print(
                    json.dumps(
                        {
                            "event": "candidate_rejected",
                            "program": source,
                            "error": str(error),
                        }
                    ),
                    flush=True,
                )
        path = self.settings.state_dir / "verified_programs.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                [
                    {
                        "id": identifier,
                        "program": self.program_sources[identifier],
                    }
                    for identifier in self.programs
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def _append_jsonl(self, name: str, item: dict[str, Any]) -> None:
        path = self.settings.state_dir / name
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(item, separators=(",", ":")) + "\n")

    def _restore_matured_labels(self) -> None:
        path = self.settings.state_dir / "matured_labels.jsonl"
        if not path.is_file():
            return
        try:
            with path.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict) or len(row["features"]) != 10:
                            raise ValueError("invalid feature vector")
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                        raise RuntimeError(
                            f"Invalid matured-label record at {path}:{line_number}: {error}"
                        ) from error
                    self.labels.append(row)
                    self.total_labels += 1
        except OSError as error:
            raise RuntimeError(f"Unable to restore matured labels: {error}") from error
        self._last_label_compaction_count = self.total_labels

    def _compact_matured_labels(self) -> None:
        path = self.settings.state_dir / "matured_labels.jsonl"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            for row in self.labels:
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.replace(temporary, path)
        self._last_label_compaction_count = self.total_labels

    def _restore_selection_history(self) -> None:
        path = self.settings.state_dir / "model_selection.jsonl"
        if not path.is_file():
            return
        try:
            with path.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("record is not an object")
                        self.selection_history.append(row)
                    except (json.JSONDecodeError, ValueError) as error:
                        raise RuntimeError(
                            f"Invalid model-selection record at {path}:{line_number}: {error}"
                        ) from error
        except OSError as error:
            raise RuntimeError(f"Unable to restore model-selection history: {error}") from error

    def _restore_strategy(self) -> None:
        path = self.settings.state_dir / "active_strategy.json"
        if not path.is_file():
            return
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            program = parse_program(saved["program"])
            formal = verify(program)
            if not formal.accepted:
                raise RuntimeError(
                    f"Persisted active strategy failed cvc5 checks: {formal.reason}"
                )
            threshold = float(saved["threshold"])
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError("invalid persisted signal threshold")
            self.active_program = program
            self.programs[program.identifier] = program
            self.program_sources[program.identifier] = program.source
            self.active_strategy_id = str(saved["strategy_id"])
            self.active_epoch = int(saved["epoch"])
            self.active_threshold = threshold
            self.active_origin = str(saved["origin"])
            remaining = max(0.0, float(saved["lock_until_unix"]) - time.time())
            self.lock_until = time.monotonic() + remaining if remaining else 0.0
            self.verification["attempted"] += 1
            self.verification["accepted"] += 1
            self.verification["queries"] += formal.solver_queries
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"Unable to restore active strategy: {error}") from error

    def _persist_strategy(self) -> None:
        path = self.settings.state_dir / "active_strategy.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "program": self.active_program.source,
                    "strategy_id": self.active_strategy_id,
                    "epoch": self.active_epoch,
                    "threshold": self.active_threshold,
                    "origin": self.active_origin,
                    "lock_until_unix": (
                        time.time() + max(0.0, self.lock_until - time.monotonic())
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def _forward_validation(self) -> dict[str, Any]:
        assert self.paper is not None
        promoted = next(
            (
                entry["strategy"]
                for entry in reversed(self.selection_history)
                if entry.get("promoted")
            ),
            None,
        )
        if promoted is None:
            return {
                "status": "NO_ADAPTIVE_MODEL_PROMOTED",
                "success_criteria_met": False,
                "trades": 0,
            }
        trades = [
            row
            for row in self.paper.closed
            if row["strategy_id"] == promoted
        ]
        if not trades:
            return {
                "status": "INSUFFICIENT_FORWARD_EVIDENCE",
                "success_criteria_met": False,
                "trades": 0,
                "strategy_id": promoted,
            }
        base = [float(row["base_net_usdt"]) for row in trades]
        stress = [float(row["stress_net_usdt"]) for row in trades]
        gross_wins = sum(value for value in stress if value > 0)
        gross_losses = -sum(value for value in stress if value < 0)
        per_symbol: dict[str, float] = defaultdict(float)
        per_regime: dict[str, float] = defaultdict(float)
        hourly_returns: dict[int, float] = defaultdict(float)
        for row in trades:
            per_symbol[row["symbol"]] += float(row["stress_net_usdt"])
            per_regime[row["regime"]] += float(row["stress_net_usdt"])
            hour = int(row["entry_ts_ms"]) // 3_600_000
            hourly_returns[hour] += float(row["stress_net_usdt"])
        positive_hours = sum(value > 0 for value in hourly_returns.values())
        block_count = len(hourly_returns)
        block_p_value = (
            sum(math.comb(block_count, k) for k in range(positive_hours, block_count + 1))
            / (2**block_count)
            if block_count
            else 1.0
        )
        promoted_attempts = max(
            1,
            sum(bool(entry.get("promoted")) for entry in self.selection_history),
        )
        significance_threshold = 0.05 / promoted_attempts
        ordered = sorted(trades, key=lambda row: row["exit_ts_ms"])
        equity = high_water = max_drawdown = 0.0
        for row in ordered:
            equity += float(row["stress_net_usdt"])
            high_water = max(high_water, equity)
            max_drawdown = max(max_drawdown, high_water - equity)
        max_drawdown_limit = (
            self.settings.max_positions * self.settings.notional_usdt * 0.1
        )
        profit_factor = (
            gross_wins / gross_losses if gross_losses > 0 else (1e6 if gross_wins > 0 else 0.0)
        )
        passed = (
            len(trades) >= 300
            and sum(base) > 0
            and sum(stress) > 0
            and profit_factor > 1.3
            and sum(stress) - max(stress) > 0
            and len(per_symbol) >= 2
            and sum(per_symbol.values()) - max(per_symbol.values()) > 0
            and len(per_regime) >= 3
            and all(value > 0 for value in per_regime.values())
            and block_count >= 10
            and block_p_value <= significance_threshold
            and max_drawdown <= max_drawdown_limit
        )
        return {
            "status": "PASS" if passed else "NOT_ESTABLISHED",
            "success_criteria_met": passed,
            "strategy_id": promoted,
            "trades": len(trades),
            "base_net_usdt": sum(base),
            "stress_net_usdt": sum(stress),
            "stress_profit_factor": profit_factor,
            "best_trade_removed_stress_net_usdt": sum(stress) - max(stress),
            "best_market_removed_stress_net_usdt": (
                sum(per_symbol.values()) - max(per_symbol.values())
            ),
            "markets": len(per_symbol),
            "regimes": len(per_regime),
            "regime_stress_net_usdt": dict(per_regime),
            "positive_hourly_blocks": positive_hours,
            "hourly_blocks": block_count,
            "hourly_sign_test_p_value": block_p_value,
            "significance_threshold": significance_threshold,
            "max_drawdown_usdt": max_drawdown,
            "max_drawdown_limit_usdt": max_drawdown_limit,
        }

    def _report_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_report < self.settings.report_seconds:
            return
        self._last_report = now
        assert self.paper is not None
        assert self.feed is not None
        metrics = self.paper.metrics()
        report = {
            "timestamp": time.time(),
            "elapsed_seconds": time.time() - self._started,
            "mode": "PUBLIC_LIVE_PAPER_ONLY",
            "real_orders": 0,
            "markets": len(self.instruments),
            "markets_with_live_books": len(self.latest_books),
            "websocket_dropped_events": self.feed.dropped_events,
            "timestamp_rejections": self.timestamp_rejections,
            "stale_rejections": self.stale_rejections,
            "host_pause_count": self.host_pause_count,
            "dreamcoder": {
                "wake_sleep_iterations": self.dream.cycles,
                "new_invented_functions": self.dream.new_inventions,
                "training_runs": self.dream.training_runs,
                "persistent_library_size": len(self.dream.programs),
                "neural_weight_tensors_restored": self.dream.weight_tensors_restored,
            },
            "cvc5": {
                **self.verification,
                "unique_verified_programs": len(self.programs),
            },
            "julia": self.julia_metrics,
            "julia_symbolic_searches": self.julia_searches,
            "julia_equations_transferred_to_dreamcoder": self.julia_equations,
            "active_strategy": {
                "id": self.active_strategy_id,
                "origin": self.active_origin,
                "threshold": self.active_threshold,
                "locked_until_unix": (
                    time.time() + max(0.0, self.lock_until - now)
                    if self.lock_until
                    else None
                ),
            },
            "labels_matured": self.total_labels,
            "pending_labels": self.pending_count,
            "unique_strategies": len(
                {row["strategy_id"] for row in self.paper.closed}
            ),
            "paper": metrics,
            "independent_forward_validation": self._forward_validation(),
        }
        assert self.output_dir is not None
        temporary = self.output_dir / "summary.json.tmp"
        summary_path = self.output_dir / "summary.json"
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary, summary_path)
        temporary = self.settings.state_dir / "current_status.json.tmp"
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary, self.settings.state_dir / "current_status.json")
        print(
            json.dumps(
                {
                    "event": "live_metrics",
                    "seconds": round(report["elapsed_seconds"]),
                    "markets": report["markets_with_live_books"],
                    "wake_sleep": self.dream.cycles,
                    "programs": len(self.programs),
                    "cvc5_verified": self.verification["accepted"],
                    "julia": self.julia_metrics.get("status"),
                    "labels": self.total_labels,
                    "paper_closed": metrics["closed_trades"],
                    "gross_usdt": round(metrics["gross_usdt"], 6),
                    "base_net_usdt": round(metrics["base"]["net_usdt"], 6),
                    "stress_net_usdt": round(metrics["stress"]["net_usdt"], 6),
                    "profit_factor": metrics["stress"]["profit_factor"],
                    "max_drawdown_usdt": round(
                        metrics["stress"]["max_drawdown_usdt"],
                        6,
                    ),
                    "independent_validation": report[
                        "independent_forward_validation"
                    ]["status"],
                    "real_orders": 0,
                }
            ),
            flush=True,
        )

    async def shutdown(self) -> None:
        if self.feed is not None:
            await self.feed.stop()
        if self.paper is not None:
            await self.paper.stop()
            self.paper.persist_snapshot(
                (self.output_dir or self.settings.run_dir) / "final_summary.json"
            )
        for task in list(self.background):
            if not task.done():
                task.cancel()
        if self.background:
            await asyncio.gather(*self.background, return_exceptions=True)
        await self.dream.stop()
        await self.julia.stop()


async def main() -> None:
    await LiveEngine(Settings.from_env()).run()
