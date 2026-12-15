import asyncio
import time
from pathlib import Path

import argon_live.paper as paper_module
import pytest
from argon_live.config import Settings
from argon_live.market import Book, Instrument, MarketState
from argon_live.paper import PaperBroker, roundtrip


def fixture_book(symbol, ts, bid, ask, size=1_000.0):
    return Book(
        symbol=symbol,
        exchange_ts_ms=ts,
        bids=((bid, size), (bid - 0.01, size)),
        asks=((ask, size), (ask + 0.01, size)),
        local_ts=ts / 1000,
    )


def test_roundtrip_costs_are_itemized_once():
    settings = Settings(
        taker_fee_bps_per_side=5.0,
        base_slippage_bps_per_side=2.0,
        stress_slippage_bps_per_side=4.0,
    )
    instrument = Instrument(
        "BTC-USDT-SWAP", "BTC", "USDT", "BTC", 0.01, 1, 0.1, 0.1
    )
    entry = fixture_book(instrument.symbol, 1_000_000, 99.99, 100.01)
    exit_book = fixture_book(instrument.symbol, 1_300_000, 100.09, 100.11)
    quantity = instrument.contracts_for_notional(100.0, entry.mid)

    outcome = roundtrip(
        settings,
        instrument,
        entry,
        exit_book,
        1,
        quantity,
        0.0,
        2_000_000,
    )

    assert outcome is not None
    assert outcome["gross_usdt"] > 0
    assert outcome["execution_shortfall_usdt"] > 0
    assert outcome["fees_usdt"] > 0
    assert outcome["base_slippage_usdt"] > 0
    assert outcome["stress_net_usdt"] < outcome["base_net_usdt"]
    assert outcome["base_net_usdt"] == (
        outcome["gross_usdt"]
        - outcome["execution_shortfall_usdt"]
        - outcome["fees_usdt"]
        - outcome["base_slippage_usdt"]
        - outcome["funding_usdt"]
    )


def test_funding_only_charged_at_observed_boundary():
    settings = Settings()
    instrument = Instrument(
        "BTC-USDT-SWAP", "BTC", "USDT", "BTC", 0.01, 1, 0.1, 0.1
    )
    entry = fixture_book(instrument.symbol, 1_000_000, 99.99, 100.01)
    exit_book = fixture_book(instrument.symbol, 1_300_000, 99.99, 100.01)
    quantity = instrument.contracts_for_notional(100.0, entry.mid)

    without_boundary = roundtrip(
        settings, instrument, entry, exit_book, 1, quantity, 0.001, 1_500_000
    )
    with_boundary = roundtrip(
        settings, instrument, entry, exit_book, 1, quantity, 0.001, 1_100_000
    )

    assert without_boundary is not None and with_boundary is not None
    assert without_boundary["funding_usdt"] == 0
    assert with_boundary["funding_usdt"] > 0


def test_sampling_interval_prevents_overlapping_labels():
    with pytest.raises(ValueError, match="prevent overlapping labels"):
        Settings(horizon_seconds=300, sample_interval_seconds=15).validate()


def test_order_flow_imbalance_uses_top_of_book_events():
    instrument = Instrument(
        "BTC-USDT-SWAP", "BTC", "USDT", "BTC", 0.01, 1, 0.1, 0.1
    )
    state = MarketState(instrument)
    state.features(fixture_book(instrument.symbol, 1_000, 99.99, 100.01, 10.0))
    state.features(
        Book(
            instrument.symbol,
            2_000,
            ((99.99, 15.0), (99.98, 15.0)),
            ((100.01, 8.0), (100.02, 8.0)),
            2.0,
        )
    )
    assert state.ofi == 7.0
    assert state.ofi_normalized > 0


def test_only_fully_executable_depth_is_accepted(tmp_path: Path):
    settings = Settings(notional_usdt=100.0, max_positions=1)
    instrument = Instrument(
        "BTC-USDT-SWAP", "BTC", "USDT", "BTC", 0.01, 1, 0.1, 0.1
    )
    entry = fixture_book(instrument.symbol, 1_000_000, 99.99, 100.01, size=0.1)
    exit_book = fixture_book(instrument.symbol, 1_300_000, 100.09, 100.11, size=0.1)
    quantity = instrument.contracts_for_notional(100.0, entry.mid)

    result = roundtrip(
        settings,
        instrument,
        entry,
        exit_book,
        1,
        quantity,
        0.0,
        2_000_000,
    )
    assert result is None


def test_open_paper_position_survives_restart(tmp_path: Path, monkeypatch):
    settings = Settings(
        state_dir=tmp_path / "state",
        max_positions=1,
        notional_usdt=100.0,
    )
    settings.state_dir.mkdir()
    run_one = tmp_path / "run-one"
    run_one.mkdir()
    run_two = tmp_path / "run-two"
    run_two.mkdir()
    instrument = Instrument(
        "BTC-USDT-SWAP", "BTC", "USDT", "BTC", 0.01, 1, 0.1, 0.1
    )
    instruments = {instrument.symbol: instrument}
    now_ms = int(time.time() * 1000)
    entry = fixture_book(instrument.symbol, now_ms, 99.99, 100.01)
    monkeypatch.setattr(
        paper_module,
        "fetch_funding",
        lambda *_: (0.0, now_ms + 600_000),
    )

    async def open_and_restore():
        first = PaperBroker(settings, instruments, run_one)
        await first._open(entry, 1, 1.0, 0.0, "test-strategy", "MID_VOL")
        restored = PaperBroker(settings, instruments, run_two)
        assert instrument.symbol in restored.positions
        assert restored.positions[instrument.symbol].strategy_id == "test-strategy"

    asyncio.run(open_and_restore())
