import asyncio
import json
import time
from types import SimpleNamespace

from argon_live.config import Settings
from argon_live.engine import LiveEngine
from argon_live.programs import parse_program


def test_matured_labels_restore_from_state(tmp_path):
    settings = Settings(
        state_dir=tmp_path / "state",
        run_dir=tmp_path / "runs",
        max_labels_in_memory=2,
    )
    settings.state_dir.mkdir()
    rows = [
        {"symbol": f"TEST{i}", "ts": i, "features": [0.0] * 10}
        for i in range(3)
    ]
    path = settings.state_dir / "matured_labels.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    engine = LiveEngine(settings)
    engine._restore_matured_labels()

    assert engine.total_labels == 3
    assert [row["symbol"] for row in engine.labels] == ["TEST1", "TEST2"]


def test_active_strategy_restores_after_restart(tmp_path):
    settings = Settings(state_dir=tmp_path / "state")
    settings.state_dir.mkdir()
    engine = LiveEngine(settings)
    engine.active_program = parse_program(
        "(lambda (madd (microprice $0) (ret3 $0)))"
    )
    engine.active_strategy_id = "persisted-strategy"
    engine.active_threshold = 0.25
    engine.active_origin = "FORMALLY_VERIFIED_ADAPTIVE"
    engine.active_epoch = 4
    engine.lock_until = time.monotonic() + 3600
    engine._persist_strategy()

    restored = LiveEngine(settings)
    restored._restore_strategy()

    assert restored.active_strategy_id == "persisted-strategy"
    assert restored.active_program.identifier == engine.active_program.identifier
    assert restored.active_threshold == 0.25
    assert restored.active_epoch == 4
    assert restored.lock_until > time.monotonic()


def _forward_trades():
    rows = []
    start = 1_700_000_000_000
    regimes = ("LOW_VOL", "MID_VOL", "HIGH_VOL")
    for i in range(300):
        rows.append(
            {
                "strategy_id": "forward-strategy",
                "symbol": f"MARKET-{i % 10}",
                "regime": regimes[i // 100],
                "entry_ts_ms": start + (i // 30) * 3_600_000 + i * 1_000,
                "exit_ts_ms": start + (i // 30) * 3_600_000 + i * 1_000 + 300_000,
                "base_net_usdt": 1.0,
                "stress_net_usdt": 1.0,
            }
        )
    return rows


def test_forward_validation_requires_all_success_gates(tmp_path):
    settings = Settings(state_dir=tmp_path / "state")
    engine = LiveEngine(settings)
    engine.selection_history = [
        {"promoted": True, "strategy": "forward-strategy"}
    ]
    engine.paper = SimpleNamespace(closed=_forward_trades())

    result = engine._forward_validation()

    assert result["status"] == "PASS"
    assert result["success_criteria_met"]
    assert result["trades"] == 300
    assert result["hourly_blocks"] >= 10
    assert result["hourly_sign_test_p_value"] <= result["significance_threshold"]

    for row in engine.paper.closed[200:]:
        row["stress_net_usdt"] = -0.1
    result = engine._forward_validation()
    assert result["status"] == "NOT_ESTABLISHED"
    assert not result["success_criteria_met"]


def test_julia_only_transfers_cvc5_verified_programs_to_dreamcoder(
    tmp_path,
    monkeypatch,
):
    settings = Settings(state_dir=tmp_path / "state")
    settings.state_dir.mkdir()
    engine = LiveEngine(settings)
    transferred = []

    async def fake_julia_request(_payload, timeout):
        return {
            "status": "SEARCH_COMPLETE",
            "equations": ["x3 + x4", "x1 + x2"],
        }

    monkeypatch.setattr(engine.julia, "request", fake_julia_request)
    monkeypatch.setattr(
        engine.dream,
        "add_library",
        lambda programs: transferred.extend(programs),
    )

    asyncio.run(engine._julia_discover([]))

    assert transferred == ["(lambda (madd (microprice $0) (ret1 $0)))"]
    assert engine.julia_equations == 1
    assert engine.verification["accepted"] == 1
    assert engine.verification["rejected"] == 1
