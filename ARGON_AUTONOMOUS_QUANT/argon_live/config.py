from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = Path(
    os.environ.get(
        "ARGON_ROOT",
        Path.home() / "ARGON_SYMBOLIC_INTELLIGENCE",
    )
)
LEGACY_RUN = Path(
    os.environ.get(
        "ARGON_LEGACY_RUN",
        LEGACY_ROOT / "DIRECT_LIVE_V2" / "run_1797255810",
    )
)
DREAMCODER_SOURCE = Path(
    os.environ.get(
        "DREAMCODER_SOURCE",
        LEGACY_ROOT / "dreamcoder",
    )
)
DREAMCODER_IMAGE = Path(
    os.environ.get(
        "DREAMCODER_IMAGE",
        LEGACY_ROOT / "dreamcoder_final_v5.sif",
    )
)
JULIA_PROJECT = Path(
    os.environ.get(
        "JULIA_PROJECT",
        Path.home() / "ARGON_JULIA",
    )
)
JULIA = os.environ.get("JULIA", "julia")
APPTAINER = os.environ.get("APPTAINER", "apptainer")


@dataclass(frozen=True)
class Settings:
    horizon_seconds: int = 300
    sample_interval_seconds: float = 300.0
    max_symbols: int = 0
    max_positions: int = 3
    notional_usdt: float = 100.0
    taker_fee_bps_per_side: float = 5.0
    base_slippage_bps_per_side: float = 2.0
    stress_slippage_bps_per_side: float = 4.0
    max_book_age_seconds: float = 2.5
    max_pending_samples: int = 20_000
    max_labels_in_memory: int = 300_000
    max_candidates: int = 256
    train_every_labels: int = 600
    min_labels_for_selection: int = 120
    report_seconds: float = 10.0
    lock_seconds: float = 21_600.0
    state_dir: Path = ROOT / "state"
    run_dir: Path = ROOT / "runs"
    okx_rest: str = "https://www.okx.com"
    okx_ws: str = "wss://ws.okx.com:8443/ws/v5/public"

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            horizon_seconds=int(os.getenv("HORIZON_SECONDS", defaults.horizon_seconds)),
            sample_interval_seconds=float(
                os.getenv("SAMPLE_INTERVAL_SECONDS", defaults.sample_interval_seconds)
            ),
            max_symbols=int(os.getenv("MAX_SYMBOLS", defaults.max_symbols)),
            max_positions=int(os.getenv("MAX_POSITIONS", defaults.max_positions)),
            notional_usdt=float(os.getenv("NOTIONAL_USDT", defaults.notional_usdt)),
            taker_fee_bps_per_side=float(
                os.getenv("TAKER_FEE_BPS_PER_SIDE", defaults.taker_fee_bps_per_side)
            ),
            base_slippage_bps_per_side=float(
                os.getenv("BASE_SLIPPAGE_BPS_PER_SIDE", defaults.base_slippage_bps_per_side)
            ),
            stress_slippage_bps_per_side=float(
                os.getenv("STRESS_SLIPPAGE_BPS_PER_SIDE", defaults.stress_slippage_bps_per_side)
            ),
            max_book_age_seconds=float(
                os.getenv("MAX_BOOK_AGE_SECONDS", defaults.max_book_age_seconds)
            ),
            max_pending_samples=int(
                os.getenv("MAX_PENDING_SAMPLES", defaults.max_pending_samples)
            ),
            max_labels_in_memory=int(
                os.getenv("MAX_LABELS_IN_MEMORY", defaults.max_labels_in_memory)
            ),
            max_candidates=int(os.getenv("MAX_CANDIDATES", defaults.max_candidates)),
            train_every_labels=int(
                os.getenv("TRAIN_EVERY_LABELS", defaults.train_every_labels)
            ),
            min_labels_for_selection=int(
                os.getenv("MIN_LABELS_FOR_SELECTION", defaults.min_labels_for_selection)
            ),
            report_seconds=float(os.getenv("REPORT_SECONDS", defaults.report_seconds)),
            lock_seconds=float(os.getenv("LOCK_SECONDS", defaults.lock_seconds)),
            state_dir=Path(os.getenv("ARGON_STATE_DIR", defaults.state_dir)),
            run_dir=Path(os.getenv("ARGON_RUN_DIR", defaults.run_dir)),
            okx_rest=os.getenv("OKX_REST", defaults.okx_rest).rstrip("/"),
            okx_ws=os.getenv("OKX_WS", defaults.okx_ws),
        )

    def validate(self) -> None:
        if self.horizon_seconds < 1:
            raise ValueError("HORIZON_SECONDS must be positive")
        if self.sample_interval_seconds <= 0:
            raise ValueError("SAMPLE_INTERVAL_SECONDS must be positive")
        if self.sample_interval_seconds < self.horizon_seconds:
            raise ValueError(
                "SAMPLE_INTERVAL_SECONDS must be at least HORIZON_SECONDS "
                "to prevent overlapping labels"
            )
        if self.max_positions < 1 or self.notional_usdt <= 0:
            raise ValueError("Paper position limits must be positive")
        if (
            self.max_candidates < 1
            or self.max_pending_samples < 1
            or self.max_labels_in_memory < 1
        ):
            raise ValueError("Candidate and pending-sample limits must be positive")
        if min(
            self.taker_fee_bps_per_side,
            self.base_slippage_bps_per_side,
            self.stress_slippage_bps_per_side,
        ) < 0:
            raise ValueError("Cost assumptions cannot be negative")
