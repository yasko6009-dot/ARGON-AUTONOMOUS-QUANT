from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from .config import JULIA, JULIA_PROJECT, ROOT


class JuliaWorker:
    def __init__(self) -> None:
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.thread_count = max(1, (os.cpu_count() or 2) // 2)

    async def start(self) -> None:
        if not JULIA_PROJECT.is_dir():
            raise RuntimeError(f"Julia project not found: {JULIA_PROJECT}")
        script = ROOT / "julia" / "worker.jl"
        self.process = await asyncio.create_subprocess_exec(
            JULIA,
            f"--project={JULIA_PROJECT}",
            f"--threads={self.thread_count}",
            "--startup-file=no",
            str(script),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            start_new_session=True,
        )
        response = await self.request({"kind": "ping"}, timeout=180)
        if response.get("status") != "READY":
            raise RuntimeError(f"Julia worker failed readiness: {response}")
        print(
            json.dumps(
                {
                    "event": "julia_ready",
                    "version": response.get("julia"),
                    "threads": response.get("threads"),
                }
            ),
            flush=True,
        )

    async def request(
        self,
        payload: dict[str, Any],
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        if (
            self.process is None
            or self.process.stdin is None
            or self.process.stdout is None
            or self.process.returncode is not None
        ):
            raise RuntimeError("Julia worker is not running")
        async with self.lock:
            self.process.stdin.write(
                (json.dumps(payload, separators=(",", ":")) + "\n").encode()
            )
            await self.process.stdin.drain()
            line = await asyncio.wait_for(self.process.stdout.readline(), timeout)
        if not line:
            raise RuntimeError("Julia worker closed its output stream")
        response = json.loads(line)
        if response.get("status") == "ERROR":
            raise RuntimeError(f"Julia worker error: {response.get('error')}")
        return response

    async def stop(self) -> None:
        if self.process is None:
            return
        if self.process.returncode is None:
            try:
                await self.request({"kind": "shutdown"}, timeout=5)
            except (RuntimeError, asyncio.TimeoutError):
                self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
