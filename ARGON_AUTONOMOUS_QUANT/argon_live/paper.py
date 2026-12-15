from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .market import Book, Instrument, fetch_funding


@dataclass
class Position:
    symbol: str
    side: int
    quantity: float
    entry_book: Book
    entry_price: float
    entry_mid: float
    entry_ts_ms: int
    entry_notional: float
    entry_exec_cost: float
    due_ts_ms: int
    funding_rate: float
    next_funding_ms: int
    strategy_id: str
    regime: str
    signal: float
    threshold: float


def _fill(book: Book, side: int, quantity: float) -> tuple[float, float] | None:
    levels = book.asks if side > 0 else book.bids
    remaining = quantity
    filled = 0.0
    cash = 0.0
    for price, size in levels:
        take = min(remaining, size)
        if take <= 0:
            continue
        filled += take
        cash += take * price
        remaining -= take
        if remaining <= max(quantity * 1e-10, 1e-12):
            return cash / filled, filled
    return None


def roundtrip(
    settings: Settings,
    instrument: Instrument,
    entry: Book,
    exit: Book,
    side: int,
    quantity: float,
    funding_rate: float,
    next_funding_ms: int,
) -> dict[str, float] | None:
    entry_execution = _fill(entry, side, quantity)
    exit_execution = _fill(exit, -side, quantity)
    if entry_execution is None or exit_execution is None:
        return None
    entry_price, entry_filled = entry_execution
    exit_price, exit_filled = exit_execution
    tolerance = max(quantity * 1e-10, 1e-12)
    if abs(entry_filled - quantity) > tolerance:
        return None
    if abs(exit_filled - quantity) > tolerance:
        return None
    gross = instrument.pnl(side, quantity, entry.mid, exit.mid)
    realized_fill = instrument.pnl(side, quantity, entry_price, exit_price)
    entry_notional = instrument.notional(quantity, entry_price)
    exit_notional = instrument.notional(quantity, exit_price)
    execution_cost = max(0.0, gross - realized_fill)
    fees = (
        entry_notional + exit_notional
    ) * settings.taker_fee_bps_per_side / 10_000.0
    base_slippage = (
        entry_notional + exit_notional
    ) * settings.base_slippage_bps_per_side / 10_000.0
    stress_slippage = (
        entry_notional + exit_notional
    ) * settings.stress_slippage_bps_per_side / 10_000.0
    funding = 0.0
    if entry.exchange_ts_ms < next_funding_ms <= exit.exchange_ts_ms:
        funding = side * funding_rate * (entry_notional + exit_notional) / 2.0
    base_net = gross - execution_cost - fees - base_slippage - funding
    return {
        "entry_price": entry_price,
        "exit_price": exit_price,
        "entry_notional": entry_notional,
        "exit_notional": exit_notional,
        "gross_usdt": gross,
        "execution_shortfall_usdt": execution_cost,
        "fees_usdt": fees,
        "base_slippage_usdt": base_slippage,
        "funding_usdt": funding,
        "base_net_usdt": base_net,
        "stress_slippage_increment_usdt": stress_slippage,
        "stress_net_usdt": base_net - stress_slippage,
    }


class PaperBroker:
    def __init__(
        self,
        settings: Settings,
        instruments: dict[str, Instrument],
        output_dir: Path,
    ) -> None:
        self.settings = settings
        self.instruments = instruments
        self.output_dir = output_dir
        self.positions: dict[str, Position] = {}
        self.reserved: set[str] = set()
        self.closed: list[dict[str, Any]] = []
        self.open_tasks: set[asyncio.Task[None]] = set()
        self.rejections: dict[str, int] = {}
        self.trade_path = output_dir / "paper_trades.jsonl"
        self.position_path = settings.state_dir / "open_positions.json"
        self.history_path = settings.state_dir / "paper_trades.jsonl"
        self.closed_position_keys: set[tuple[str, int]] = set()
        self._restore_trade_history()
        self._restore_positions()

    def _restore_trade_history(self) -> None:
        if not self.history_path.is_file():
            return
        try:
            with self.history_path.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict) or "strategy_id" not in row:
                            raise ValueError("invalid trade record")
                        self.closed.append(row)
                        self.closed_position_keys.add(
                            (str(row["symbol"]), int(row["entry_ts_ms"]))
                        )
                    except (json.JSONDecodeError, ValueError) as error:
                        raise RuntimeError(
                            f"Invalid paper-trade record at {self.history_path}:{line_number}: {error}"
                        ) from error
        except OSError as error:
            raise RuntimeError(f"Unable to restore paper-trade history: {error}") from error

    def _book_json(self, book: Book) -> dict[str, Any]:
        return {
            "symbol": book.symbol,
            "exchange_ts_ms": book.exchange_ts_ms,
            "bids": book.bids,
            "asks": book.asks,
            "local_ts": book.local_ts,
        }

    def _persist_positions(self) -> None:
        rows = []
        for position in self.positions.values():
            rows.append(
                {
                    "symbol": position.symbol,
                    "side": position.side,
                    "quantity": position.quantity,
                    "entry_book": self._book_json(position.entry_book),
                    "entry_price": position.entry_price,
                    "entry_mid": position.entry_mid,
                    "entry_ts_ms": position.entry_ts_ms,
                    "entry_notional": position.entry_notional,
                    "entry_exec_cost": position.entry_exec_cost,
                    "due_ts_ms": position.due_ts_ms,
                    "funding_rate": position.funding_rate,
                    "next_funding_ms": position.next_funding_ms,
                    "strategy_id": position.strategy_id,
                    "regime": position.regime,
                    "signal": position.signal,
                    "threshold": position.threshold,
                }
            )
        temporary = self.position_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        os.replace(temporary, self.position_path)

    def _restore_positions(self) -> None:
        if not self.position_path.is_file():
            return
        try:
            saved = json.loads(self.position_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Unable to read open paper positions: {error}") from error
        for row in saved:
            symbol = row["symbol"]
            if (symbol, int(row["entry_ts_ms"])) in self.closed_position_keys:
                continue
            if symbol not in self.instruments:
                raise RuntimeError(
                    f"Cannot resume paper position for unavailable market {symbol}"
                )
            data = row["entry_book"]
            book = Book(
                symbol=data["symbol"],
                exchange_ts_ms=int(data["exchange_ts_ms"]),
                bids=tuple((float(p), float(q)) for p, q in data["bids"]),
                asks=tuple((float(p), float(q)) for p, q in data["asks"]),
                local_ts=float(data["local_ts"]),
            )
            self.positions[symbol] = Position(
                symbol=symbol,
                side=int(row["side"]),
                quantity=float(row["quantity"]),
                entry_book=book,
                entry_price=float(row["entry_price"]),
                entry_mid=float(row["entry_mid"]),
                entry_ts_ms=int(row["entry_ts_ms"]),
                entry_notional=float(row["entry_notional"]),
                entry_exec_cost=float(row["entry_exec_cost"]),
                due_ts_ms=int(row["due_ts_ms"]),
                funding_rate=float(row["funding_rate"]),
                next_funding_ms=int(row["next_funding_ms"]),
                strategy_id=str(row["strategy_id"]),
                regime=str(row["regime"]),
                signal=float(row["signal"]),
                threshold=float(row["threshold"]),
            )
        if len(self.positions) > self.settings.max_positions:
            raise RuntimeError("Persisted paper exposure exceeds configured position limit")
        if len(self.positions) != len(saved):
            self._persist_positions()

    @property
    def active_count(self) -> int:
        return len(self.positions) + len(self.reserved)

    def on_book(
        self,
        book: Book,
        strategy_id: str,
        score: float,
        threshold: float,
        regime: str,
    ) -> None:
        position = self.positions.get(book.symbol)
        if position is not None:
            if book.exchange_ts_ms >= position.due_ts_ms:
                self._close(position, book)
            return
        if book.symbol in self.reserved or self.active_count >= self.settings.max_positions:
            return
        if not math.isfinite(score) or abs(score) <= threshold:
            return
        self.reserved.add(book.symbol)
        task = asyncio.create_task(
            self._open(
                book,
                1 if score > 0 else -1,
                score,
                threshold,
                strategy_id,
                regime,
            ),
            name=f"paper-open-{book.symbol}",
        )
        self.open_tasks.add(task)
        task.add_done_callback(self.open_tasks.discard)

    async def _open(
        self,
        book: Book,
        side: int,
        score: float,
        threshold: float,
        strategy_id: str,
        regime: str,
    ) -> None:
        try:
            if (
                time.time() * 1000.0 - book.exchange_ts_ms
                > self.settings.max_book_age_seconds * 1000.0
            ):
                self._reject("stale_entry_book")
                return
            if self.active_count > self.settings.max_positions:
                return
            instrument = self.instruments[book.symbol]
            quantity = instrument.contracts_for_notional(
                self.settings.notional_usdt,
                book.mid,
            )
            if quantity <= 0:
                self._reject("below_contract_minimum")
                return
            execution = _fill(book, side, quantity)
            if execution is None:
                self._reject("insufficient_entry_depth")
                return
            entry_price, filled_quantity = execution
            if abs(filled_quantity - quantity) > max(quantity * 1e-10, 1e-12):
                self._reject("partial_entry_not_simulated")
                return
            try:
                rate, next_funding_ms = await asyncio.to_thread(
                    fetch_funding,
                    self.settings,
                    book.symbol,
                )
            except Exception as error:
                print(
                    json.dumps(
                        {
                            "event": "paper_open_skipped",
                            "symbol": book.symbol,
                            "reason": "funding_unavailable",
                            "error": str(error),
                        }
                    ),
                    flush=True,
                )
                return
            if (
                time.time() * 1000.0 - book.exchange_ts_ms
                > self.settings.max_book_age_seconds * 1000.0
            ):
                self._reject("stale_entry_book_after_funding")
                return
            notional = instrument.notional(quantity, entry_price)
            exec_cost = side * quantity * (
                entry_price - book.mid
            ) * instrument.contract_value * instrument.contract_multiplier
            if instrument.contract_ccy == "USDT":
                exec_cost = side * notional * (entry_price / book.mid - 1.0)
            self.positions[book.symbol] = Position(
                symbol=book.symbol,
                side=side,
                quantity=quantity,
                entry_book=book,
                entry_price=entry_price,
                entry_mid=book.mid,
                entry_ts_ms=book.exchange_ts_ms,
                entry_notional=notional,
                entry_exec_cost=max(0.0, exec_cost),
                due_ts_ms=book.exchange_ts_ms + self.settings.horizon_seconds * 1000,
                funding_rate=rate,
                next_funding_ms=next_funding_ms,
                strategy_id=strategy_id,
                regime=regime,
                signal=score,
                threshold=threshold,
            )
            self._persist_positions()
            print(
                json.dumps(
                    {
                        "event": "paper_open",
                        "symbol": book.symbol,
                        "side": side,
                        "quantity_contracts": quantity,
                        "entry_price": entry_price,
                        "mid": book.mid,
                        "notional_usdt": notional,
                        "strategy": strategy_id,
                        "real_orders": 0,
                    }
                ),
                flush=True,
            )
        finally:
            self.reserved.discard(book.symbol)

    def _close(self, position: Position, book: Book) -> None:
        instrument = self.instruments[position.symbol]
        costs = roundtrip(
            self.settings,
            instrument,
            position.entry_book,
            book,
            position.side,
            position.quantity,
            position.funding_rate,
            position.next_funding_ms,
        )
        if costs is None:
            self._reject("insufficient_exit_depth")
            return
        if abs(costs["entry_price"] - position.entry_price) > 1e-9:
            raise RuntimeError("paper entry price changed during round-trip accounting")
        trade = {
            "symbol": position.symbol,
            "strategy_id": position.strategy_id,
            "regime": position.regime,
            "side": position.side,
            "quantity_contracts": position.quantity,
            "entry_ts_ms": position.entry_ts_ms,
            "exit_ts_ms": book.exchange_ts_ms,
            "horizon_seconds": self.settings.horizon_seconds,
            "late_exit_seconds": max(
                0.0,
                (book.exchange_ts_ms - position.due_ts_ms) / 1000.0,
            ),
            "entry_mid": position.entry_mid,
            "entry_fill": position.entry_price,
            "exit_mid": book.mid,
            "exit_fill": costs["exit_price"],
            "gross_usdt": costs["gross_usdt"],
            "execution_shortfall_usdt": costs["execution_shortfall_usdt"],
            "fees_usdt": costs["fees_usdt"],
            "base_slippage_usdt": costs["base_slippage_usdt"],
            "funding_usdt": costs["funding_usdt"],
            "base_net_usdt": costs["base_net_usdt"],
            "stress_slippage_increment_usdt": costs[
                "stress_slippage_increment_usdt"
            ],
            "stress_net_usdt": costs["stress_net_usdt"],
            "signal": position.signal,
            "threshold": position.threshold,
            "real_orders": 0,
        }
        self.closed.append(trade)
        self.closed_position_keys.add((position.symbol, position.entry_ts_ms))
        for path in (self.trade_path, self.history_path):
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(trade, separators=(",", ":")) + "\n")
        del self.positions[position.symbol]
        self._persist_positions()
        print(
            json.dumps(
                {
                    "event": "paper_close",
                    "symbol": position.symbol,
                    "side": position.side,
                    "base_net_usdt": round(costs["base_net_usdt"], 8),
                    "stress_net_usdt": round(costs["stress_net_usdt"], 8),
                    "late_exit_seconds": trade["late_exit_seconds"],
                    "real_orders": 0,
                }
            ),
            flush=True,
        )

    def _reject(self, reason: str) -> None:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1

    def metrics(self) -> dict[str, Any]:
        base = [float(row["base_net_usdt"]) for row in self.closed]
        stress = [float(row["stress_net_usdt"]) for row in self.closed]

        def summarize(values: list[float]) -> dict[str, float | int | None]:
            wins = sum(value for value in values if value > 0)
            losses = -sum(value for value in values if value < 0)
            equity = 0.0
            high_water = 0.0
            drawdown = 0.0
            for value in values:
                equity += value
                high_water = max(high_water, equity)
                drawdown = max(drawdown, high_water - equity)
            return {
                "net_usdt": sum(values),
                "profit_factor": wins / losses if losses > 0 else None,
                "max_drawdown_usdt": drawdown,
                "wins": sum(value > 0 for value in values),
                "losses": sum(value < 0 for value in values),
            }

        return {
            "closed_trades": len(self.closed),
            "open_positions": len(self.positions),
            "reserved_entries": len(self.reserved),
            "gross_usdt": sum(row["gross_usdt"] for row in self.closed),
            "execution_shortfall_usdt": sum(
                row["execution_shortfall_usdt"] for row in self.closed
            ),
            "fees_usdt": sum(row["fees_usdt"] for row in self.closed),
            "base_slippage_usdt": sum(
                row["base_slippage_usdt"] for row in self.closed
            ),
            "funding_usdt": sum(row["funding_usdt"] for row in self.closed),
            "base": summarize(base),
            "stress_slippage_increment_usdt": sum(
                row["stress_slippage_increment_usdt"] for row in self.closed
            ),
            "stress": summarize(stress),
            "rejections": dict(self.rejections),
            "funding_open_positions": {
                symbol: {
                    "rate": position.funding_rate,
                    "next_funding_ms": position.next_funding_ms,
                }
                for symbol, position in self.positions.items()
            },
            "unresolved_positions": [
                {
                    "symbol": position.symbol,
                    "side": position.side,
                    "quantity_contracts": position.quantity,
                    "entry_price": position.entry_price,
                    "entry_ts_ms": position.entry_ts_ms,
                    "due_ts_ms": position.due_ts_ms,
                    "strategy_id": position.strategy_id,
                }
                for position in self.positions.values()
            ],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "timestamp": time.time(),
            "mode": "PUBLIC_LIVE_PAPER_ONLY",
            "real_orders": 0,
            "cost_assumptions": {
                "taker_fee_bps_per_side": self.settings.taker_fee_bps_per_side,
                "base_slippage_bps_per_side": self.settings.base_slippage_bps_per_side,
                "stress_slippage_bps_per_side": self.settings.stress_slippage_bps_per_side,
                "funding": "public rate, charged only at an observed funding boundary",
            },
            "metrics": self.metrics(),
        }

    def persist_snapshot(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.snapshot(), indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    async def stop(self) -> None:
        if self.open_tasks:
            await asyncio.gather(*self.open_tasks, return_exceptions=True)

