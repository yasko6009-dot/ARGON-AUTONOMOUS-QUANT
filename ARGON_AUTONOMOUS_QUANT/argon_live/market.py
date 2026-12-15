from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import websockets

from .config import Settings
from .programs import FEATURES


def _http_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "ARGON-paper-research/0.1"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    if payload.get("code") != "0":
        raise RuntimeError(f"OKX public API error for {url}: {payload}")
    return payload


@dataclass(frozen=True)
class Instrument:
    symbol: str
    base_ccy: str
    quote_ccy: str
    contract_ccy: str
    contract_value: float
    contract_multiplier: float
    lot_size: float
    min_size: float

    def __post_init__(self) -> None:
        if min(
            self.contract_value,
            self.contract_multiplier,
            self.lot_size,
            self.min_size,
        ) <= 0:
            raise ValueError(f"Invalid contract metadata for {self.symbol}")
        if self.contract_ccy not in {self.base_ccy, self.quote_ccy}:
            raise ValueError(f"Unsupported linear contract denomination: {self.symbol}")

    def contract_notional(self, price: float) -> float:
        face = self.contract_value * self.contract_multiplier
        return face * price if self.contract_ccy == self.base_ccy else face

    def contracts_for_notional(self, notional: float, price: float) -> float:
        raw = notional / self.contract_notional(price)
        lots = math.floor(raw / self.lot_size + 1e-12)
        quantity = lots * self.lot_size
        return quantity if quantity >= self.min_size else 0.0

    def pnl(self, side: int, quantity: float, entry: float, exit: float) -> float:
        face = quantity * self.contract_value * self.contract_multiplier
        if self.contract_ccy == self.base_ccy:
            return side * face * (exit - entry)
        return side * face * (exit / entry - 1.0)

    def notional(self, quantity: float, price: float) -> float:
        return quantity * self.contract_notional(price)


@dataclass(frozen=True)
class Book:
    symbol: str
    exchange_ts_ms: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    local_ts: float

    @property
    def bid(self) -> float:
        return self.bids[0][0]

    @property
    def ask(self) -> float:
        return self.asks[0][0]

    @property
    def bid_size(self) -> float:
        return self.bids[0][1]

    @property
    def ask_size(self) -> float:
        return self.asks[0][1]

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        return (self.ask - self.bid) / self.mid * 10_000.0


@dataclass(frozen=True)
class Trade:
    symbol: str
    exchange_ts_ms: int
    side: str
    size: float


@dataclass(frozen=True)
class Event:
    kind: str
    value: Book | Trade


def load_instruments(settings: Settings) -> dict[str, Instrument]:
    url = f"{settings.okx_rest}/api/v5/public/instruments?instType=SWAP"
    payload = _http_json(url)
    instruments: dict[str, Instrument] = {}
    for row in payload["data"]:
        symbol = row["instId"]
        if (
            row.get("state") != "live"
            or row.get("ctType") != "linear"
            or row.get("settleCcy") != "USDT"
            or not symbol.endswith("-USDT-SWAP")
        ):
            continue
        base_ccy = row.get("baseCcy") or symbol.split("-", 1)[0]
        contract_ccy = row.get("ctValCcy", "")
        if contract_ccy not in {base_ccy, "USDT"}:
            continue
        try:
            instrument = Instrument(
                symbol=symbol,
                base_ccy=base_ccy,
                quote_ccy="USDT",
                contract_ccy=contract_ccy,
                contract_value=float(row["ctVal"]),
                contract_multiplier=float(row.get("ctMult") or 1.0),
                lot_size=float(row["lotSz"]),
                min_size=float(row["minSz"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        instruments[symbol] = instrument
    if not instruments:
        raise RuntimeError("OKX returned no eligible linear USDT swaps")
    if settings.max_symbols:
        instruments = dict(sorted(instruments.items())[: settings.max_symbols])
    return instruments


def fetch_funding(settings: Settings, symbol: str) -> tuple[float, int]:
    query = urlencode({"instId": symbol})
    payload = _http_json(
        f"{settings.okx_rest}/api/v5/public/funding-rate?{query}"
    )
    rows = payload.get("data", [])
    if len(rows) != 1:
        raise RuntimeError(f"Unexpected funding response for {symbol}: {payload}")
    rate = float(rows[0]["fundingRate"])
    next_funding_ms = int(rows[0]["nextFundingTime"])
    if not math.isfinite(rate) or next_funding_ms <= 0:
        raise RuntimeError(f"Invalid funding data for {symbol}: {rows[0]}")
    return rate, next_funding_ms


class MarketFeed:
    def __init__(
        self,
        settings: Settings,
        instruments: dict[str, Instrument],
        queue: asyncio.Queue[Event],
    ) -> None:
        self.settings = settings
        self.instruments = instruments
        self.queue = queue
        self.tasks: list[asyncio.Task[None]] = []
        self.dropped_events = 0

    async def start(self) -> None:
        symbols = sorted(self.instruments)
        groups = [symbols[i : i + 20] for i in range(0, len(symbols), 20)]
        for index, group in enumerate(groups):
            self.tasks.append(
                asyncio.create_task(
                    self._worker(group, index * 0.5),
                    name=f"okx-ws-{index}",
                )
            )
        print(
            json.dumps(
                {
                    "event": "okx_subscription_started",
                    "symbols": len(symbols),
                    "websocket_groups": len(groups),
                }
            ),
            flush=True,
        )

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _publish(self, event: Event) -> None:
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.dropped_events += 1
            except asyncio.QueueEmpty:
                pass
        await self.queue.put(event)

    async def _worker(self, symbols: list[str], initial_delay: float) -> None:
        await asyncio.sleep(initial_delay)
        while True:
            try:
                async with websockets.connect(
                    self.settings.okx_ws,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                    max_size=2**22,
                ) as socket:
                    for channel in ("books5", "trades"):
                        await socket.send(
                            json.dumps(
                                {
                                    "op": "subscribe",
                                    "args": [
                                        {"channel": channel, "instId": symbol}
                                        for symbol in symbols
                                    ],
                                }
                            )
                        )
                        await asyncio.sleep(0.12)
                    last_message = time.monotonic()
                    while True:
                        try:
                            raw = await asyncio.wait_for(socket.recv(), timeout=12.0)
                        except asyncio.TimeoutError:
                            if time.monotonic() - last_message > 28:
                                raise TimeoutError("OKX feed stale for 28 seconds")
                            await socket.send("ping")
                            continue
                        last_message = time.monotonic()
                        if raw == "pong":
                            continue
                        message = json.loads(raw)
                        if message.get("event") == "error":
                            raise RuntimeError(f"OKX subscription rejected: {message}")
                        if "arg" not in message or "data" not in message:
                            continue
                        channel = message["arg"].get("channel")
                        for item in message["data"]:
                            symbol = message["arg"].get("instId", "")
                            if symbol not in self.instruments:
                                continue
                            if channel == "books5":
                                book = self._book(symbol, item)
                                if book is not None:
                                    await self._publish(Event("book", book))
                            elif channel == "trades":
                                trade = self._trade(symbol, item)
                                if trade is not None:
                                    await self._publish(Event("trade", trade))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                print(
                    json.dumps(
                        {
                            "event": "okx_websocket_reconnect",
                            "group": symbols[0],
                            "error": str(error),
                        }
                    ),
                    flush=True,
                )
                await asyncio.sleep(2.0)

    def _book(self, symbol: str, item: dict[str, Any]) -> Book | None:
        try:
            bids = tuple(
                (float(level[0]), float(level[1]))
                for level in item["bids"]
                if float(level[0]) > 0 and float(level[1]) > 0
            )
            asks = tuple(
                (float(level[0]), float(level[1]))
                for level in item["asks"]
                if float(level[0]) > 0 and float(level[1]) > 0
            )
            ts_ms = int(item["ts"])
        except (KeyError, TypeError, ValueError):
            return None
        if not bids or not asks or bids[0][0] > asks[0][0]:
            return None
        age_ms = time.time() * 1000.0 - ts_ms
        if age_ms < -1000 or age_ms > self.settings.max_book_age_seconds * 1000:
            return None
        return Book(symbol, ts_ms, bids, asks, time.monotonic())

    @staticmethod
    def _trade(symbol: str, item: dict[str, Any]) -> Trade | None:
        try:
            side = str(item["side"])
            size = float(item["sz"])
            ts_ms = int(item["ts"])
        except (KeyError, TypeError, ValueError):
            return None
        if side not in {"buy", "sell"} or not math.isfinite(size) or size <= 0:
            return None
        return Trade(symbol, ts_ms, side, size)


@dataclass
class MarketState:
    instrument: Instrument
    history: deque[tuple[int, float]] = field(
        default_factory=lambda: deque(maxlen=180)
    )
    trades: deque[Trade] = field(default_factory=deque)
    previous_book: Book | None = None
    last_sample_ts_ms: int = 0
    ofi: float = 0.0
    ofi_normalized: float = 0.0
    trade_imbalance: float = 0.0
    funding_rate: float = 0.0

    def on_trade(self, trade: Trade) -> None:
        self.trades.append(trade)
        cutoff = trade.exchange_ts_ms - 30_000
        while self.trades and self.trades[0].exchange_ts_ms < cutoff:
            self.trades.popleft()
        total = sum(item.size for item in self.trades)
        self.trade_imbalance = (
            100.0
            * sum(item.size if item.side == "buy" else -item.size for item in self.trades)
            / total
            if total > 0
            else 0.0
        )

    def features(self, book: Book) -> np.ndarray:
        previous = self.previous_book
        if previous is not None:
            bid_delta = (
                book.bid_size
                if book.bid > previous.bid
                else -previous.bid_size
                if book.bid < previous.bid
                else book.bid_size - previous.bid_size
            )
            ask_delta = (
                -book.ask_size
                if book.ask < previous.ask
                else previous.ask_size
                if book.ask > previous.ask
                else -(book.ask_size - previous.ask_size)
            )
            self.ofi = bid_delta + ask_delta
            self.ofi_normalized = 100.0 * self.ofi / max(
                book.bid_size + book.ask_size,
                1e-12,
            )
        self.previous_book = book

        if (
            not self.history
            or book.exchange_ts_ms - self.history[-1][0] >= 1000
        ):
            self.history.append((book.exchange_ts_ms, book.mid))
        mids = np.asarray([price for _, price in self.history], dtype=np.float64)
        ret = []
        for lag in (1, 3, 6, 12, 24):
            ret.append(
                math.log(mids[-1] / mids[-1 - lag]) * 10_000.0
                if len(mids) > lag
                else 0.0
            )
        volatility = (
            float(np.diff(np.log(mids)).std() * 10_000.0)
            if len(mids) > 2
            else 0.0
        )
        size = book.bid_size + book.ask_size
        imbalance = 100.0 * (book.bid_size - book.ask_size) / max(size, 1e-12)
        microprice = (
            book.ask * book.bid_size + book.bid * book.ask_size
        ) / max(size, 1e-12)
        microprice_edge = (microprice / book.mid - 1.0) * 10_000.0
        coverage = min(100.0, len(mids) / 25.0 * 100.0)
        features = np.asarray(
            [
                imbalance,
                book.spread_bps,
                microprice_edge,
                *ret,
                volatility,
                coverage,
            ],
            dtype=np.float64,
        )
        if features.shape != (len(FEATURES),) or not np.isfinite(features).all():
            raise ValueError(f"Invalid market feature vector for {book.symbol}")
        return features
