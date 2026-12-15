from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    APPTAINER,
    DREAMCODER_IMAGE,
    DREAMCODER_SOURCE,
    LEGACY_RUN,
    ROOT,
)


class DreamCoderService:
    def __init__(self, state_dir: Path, max_candidates: int) -> None:
        self.state_dir = state_dir
        self.max_candidates = max_candidates
        self.process: asyncio.subprocess.Process | None = None
        self.training_process: asyncio.subprocess.Process | None = None
        self.train_lock = asyncio.Lock()
        self.programs: list[str] = []
        self.cycles = 0
        self.new_inventions = 0
        self.weight_tensors_restored = 0
        self.training_runs = 0
        self.extra_library: list[str] = []

    def _command(self, mode: str) -> list[str]:
        required = (DREAMCODER_IMAGE, DREAMCODER_SOURCE, LEGACY_RUN)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"DreamCoder runtime artifacts missing: {missing}")
        return [
            APPTAINER,
            "exec",
            "--cleanenv",
            "--bind",
            f"{self.state_dir}:/work",
            "--bind",
            f"{LEGACY_RUN}:/legacy:ro",
            "--bind",
            f"{DREAMCODER_SOURCE}:/dreamcoder:ro",
            "--bind",
            f"{ROOT}:/app:ro",
            str(DREAMCODER_IMAGE),
            "bash",
            "/app/dream/run_dream.sh",
            mode,
        ]

    async def start(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if not (self.state_dir / "live_checkpoint.pkl").exists():
            checkpoint = LEGACY_RUN / "live_checkpoint.pkl"
            if checkpoint.is_file():
                shutil.copy2(checkpoint, self.state_dir / "live_checkpoint.pkl")
        for name in (
            "PROGRAM_REGISTRY.json",
            "learned.json",
            "seed_programs.json",
            "live_library.json",
        ):
            source = LEGACY_RUN / name
            destination = self.state_dir / name
            if source.is_file() and not destination.exists():
                shutil.copy2(source, destination)
        if (self.state_dir / "live_library.json").is_file():
            saved_library = json.loads(
                (self.state_dir / "live_library.json").read_text(encoding="utf-8")
            )
            if isinstance(saved_library, list):
                self.extra_library = [
                    item for item in saved_library if isinstance(item, str)
                ]
        self.process = await asyncio.create_subprocess_exec(
            *self._command("serve"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            start_new_session=True,
        )
        assert self.process.stdout is not None
        while True:
            line = await asyncio.wait_for(self.process.stdout.readline(), timeout=180)
            if not line:
                raise RuntimeError("DreamCoder serve process exited before handshake")
            text = line.decode(errors="replace").rstrip()
            if text.startswith("ARGON_JSON "):
                result = json.loads(text[len("ARGON_JSON ") :])
                self.programs = list(result["programs"])[: self.max_candidates]
                break
            print(json.dumps({"event": "dreamcoder_startup", "line": text}), flush=True)
        self._merge_saved_programs()
        self._persist_programs()
        print(
            json.dumps(
                {
                    "event": "dreamcoder_ready",
                    "programs": len(self.programs),
                    "checkpoint_reused": (self.state_dir / "live_checkpoint.pkl").exists(),
                }
            ),
            flush=True,
        )

    def _merge_saved_programs(self) -> None:
        for path in (
            self.state_dir / "learned.json",
            self.state_dir / "seed_programs.json",
            self.state_dir / "PROGRAM_REGISTRY.json",
            self.state_dir / "programs.json",
        ):
            if not path.is_file():
                continue
            try:
                values = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(values, list):
                self.programs.extend(
                    item for item in values if isinstance(item, str)
                )
        self.programs = list(dict.fromkeys(self.programs))[: self.max_candidates]

    def add_library(self, programs: list[str]) -> None:
        self.extra_library = list(
            dict.fromkeys(self.extra_library + programs)
        )
        self._persist_library()

    def _persist_library(self) -> None:
        temporary = self.state_dir / "live_library.json.tmp"
        temporary.write_text(
            json.dumps(self.extra_library, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.state_dir / "live_library.json")

    def _persist_programs(self) -> None:
        temporary = self.state_dir / "programs.json.tmp"
        temporary.write_text(json.dumps(self.programs, indent=2), encoding="utf-8")
        os.replace(temporary, self.state_dir / "programs.json")

    async def train(self, rows: list[dict[str, Any]]) -> list[str]:
        if len(rows) < 90:
            return []
        async with self.train_lock:
            matrix = np.asarray([row["features"] for row in rows], dtype=np.float64)
            outcomes = np.asarray(
                [row["directional_bps"] for row in rows],
                dtype=np.float64,
            )
            symbols = sorted({row["symbol"] for row in rows})
            symbol_groups = {
                symbol: index % 3 for index, symbol in enumerate(symbols)
            }
            groups = np.asarray(
                [symbol_groups[row["symbol"]] for row in rows],
                dtype=np.int64,
            )
            long_returns = np.asarray(
                [row["long_base_bps"] + 25.0 for row in rows],
                dtype=np.float64,
            )
            short_returns = np.asarray(
                [row["short_base_bps"] + 25.0 for row in rows],
                dtype=np.float64,
            )
            if any(np.sum(groups == group) < 30 for group in range(3)):
                return []
            np.savez(
                self.state_dir / "train.npz",
                X=matrix,
                Y=outcomes,
                S=groups,
                LRET=long_returns,
                SRET=short_returns,
            )
            process = await asyncio.create_subprocess_exec(
                *self._command("learn"),
                stdout=asyncio.subprocess.PIPE,
                stderr=None,
                start_new_session=True,
            )
            self.training_process = process
            assert process.stdout is not None
            discovered: list[str] = []
            try:
                async for raw in process.stdout:
                    text = raw.decode(errors="replace").rstrip()
                    cycle = re.search(
                        r"LIVE_WAKE_SLEEP:\s*(\d+)\s+INVENTED:\s*(\d+)",
                        text,
                    )
                    if cycle:
                        self.cycles += 1
                        self.new_inventions = max(
                            self.new_inventions,
                            int(cycle.group(2)),
                        )
                    restored = re.search(r"NEURAL_TENSORS_RESTORED:\s*(\d+)", text)
                    if restored:
                        self.weight_tensors_restored = int(restored.group(1))
                    print(
                        json.dumps(
                            {"event": "dreamcoder_learning", "line": text}
                        ),
                        flush=True,
                    )
                    if text == "LIVE_LEARNING_COMPLETE":
                        break
                exit_code = await process.wait()
            finally:
                if process.returncode is None:
                    process.terminate()
                    await process.wait()
                self.training_process = None
            if exit_code != 0:
                raise RuntimeError(f"DreamCoder learning exited with {exit_code}")
            learned = self.state_dir / "learned.json"
            if learned.is_file():
                value = json.loads(learned.read_text(encoding="utf-8"))
                if isinstance(value, list):
                    discovered = [item for item in value if isinstance(item, str)]
            self.programs = list(dict.fromkeys(self.programs + discovered))[
                : self.max_candidates
            ]
            self._persist_programs()
            self._persist_library()
            self.training_runs += 1
            return discovered

    async def stop(self) -> None:
        if self.training_process is not None and self.training_process.returncode is None:
            self.training_process.terminate()
            try:
                await asyncio.wait_for(self.training_process.wait(), 5)
            except asyncio.TimeoutError:
                self.training_process.kill()
                await self.training_process.wait()
        if self.process is None:
            return
        if self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
