# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""An opt-in bridge to a third-party inference engine running on this machine.

The engine is a separate program the user installed and, usually, started themselves: Colibri's
``coli serve``, Magnitude's local server, or any other process that speaks an OpenAI-compatible
``/v1/chat/completions``. This module never installs, downloads or looks anything up on ``PATH``.

Two things distinguish this path from the native one, and both are visible in the output rather
than buried in the code: the weights are held by a process LiteResident does not shard, so no
shard handshake, window accounting or hit-rate telemetry exists for it, and the RAM the engine
occupies is this laptop's RAM, so the memory guard treats it exactly like a local load.
"""

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from literesident.config import (
    ExternalEngineLaunchSettings,
    ExternalEngineSettings,
    external_engine_key,
)
from literesident.models.base import (
    BackendError,
    BackendStatus,
    GenerationRequest,
    LoadedModel,
    RemoteModel,
    StreamEvent,
)
from literesident.models.openai_compat import OpenAiCompatBackend

#: Shown wherever a response or a model row describes how it was produced.
EXTERNAL_RUNTIME_NOTE = "External engine: not LiteResident sharded runtime"


class ExternalEngineBackend:
    """One configured engine, addressed as ``external:<id>``.

    ``launch`` is optional and, when present, the only way this class starts a process. Without
    it the endpoint must already be up, and a request that finds it down fails instead of quietly
    running the model somewhere else.
    """

    runs_remotely = False
    external_engine = True
    #: A whole-model fallback into this backend is never taken; a profile names it explicitly.
    exclusive_model_residency = False

    def __init__(
        self,
        key: str,
        config: ExternalEngineSettings,
        *,
        transport: Any | None = None,
        popen: Any | None = None,
    ) -> None:
        if external_engine_key(f"external:{key}") is None:
            raise ValueError(f"invalid external engine id {key!r}")
        self.key = key
        self.name = f"external:{key}"
        self.config = config
        self.display_name = config.display_name or key
        self.supports_tools = config.supports_tools
        self.runtime_note = EXTERNAL_RUNTIME_NOTE
        self._process: Any | None = None
        self._spawn_lock = asyncio.Lock()
        self._popen = popen or _default_popen
        self._inner = OpenAiCompatBackend(
            config,
            name=self.name,
            transport=transport,
            display_name=self.describe(),
        )

    def describe(self) -> str:
        return f"{self.display_name} (external engine at {self.config.base_url})"

    @property
    def owned_pid(self) -> int | None:
        """The process LiteResident started, if it started one."""
        pid = getattr(self._process, "pid", None)
        return int(pid) if pid else None

    async def ping(self) -> BackendStatus:
        return await self._inner.ping()

    async def list_models(self) -> list[RemoteModel]:
        return await self._inner.list_models()

    async def loaded_models(self) -> list[LoadedModel] | None:
        return await self._inner.loaded_models()

    async def preload(self, request: GenerationRequest) -> None:
        raise BackendError(
            f"{self.display_name} owns its own weights, so there is nothing for LiteResident "
            "to preload. Send a message; the engine loads what it serves."
        )

    async def unload_model(self, model_name: str) -> None:
        await self._inner.unload_model(model_name)

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        await self._ensure_reachable()
        async for event in self._inner.stream(request):
            yield event

    async def _ensure_reachable(self) -> None:
        """Probe once, start the engine only if configured to, then refuse plainly."""
        status = await self._inner.ping()
        if status.reachable or self.config.launch is None:
            if not status.reachable:
                raise BackendError(
                    f"{self.describe()} is not reachable. Start it yourself, or add a "
                    "backends.external.<id>.launch command; LiteResident will not install it "
                    "and will not run this model somewhere else instead."
                )
            return
        async with self._spawn_lock:
            if (await self._inner.ping()).reachable:
                return
            await asyncio.to_thread(self._start, self.config.launch)
            deadline = time.monotonic() + self.config.launch.ready_timeout_seconds
            while time.monotonic() < deadline:
                if (await self._inner.ping()).reachable:
                    return
                if getattr(self._process, "poll", lambda: None)() is not None:
                    break
                await asyncio.sleep(self.config.launch.poll_interval_seconds)
        code = getattr(self._process, "returncode", None)
        await self.stop_owned_process()
        raise BackendError(
            f"{self.display_name} started but never answered on {self.config.base_url}"
            + (f" (it exited with code {code})" if code is not None else "")
            + f" within {self.config.launch.ready_timeout_seconds:g}s"
        )

    def _start(self, launch: ExternalEngineLaunchSettings) -> None:
        """Run the configured command. The executable must already be on disk, by name."""
        candidate = Path(launch.command)
        if not candidate.is_absolute():
            raise BackendError(
                f"backends.external.{self.key}.launch.command must be an absolute path to an "
                f"installed executable, got {launch.command!r}"
            )
        if not candidate.is_file():
            raise BackendError(
                f"{launch.command!r} does not exist; install {self.display_name} yourself, "
                "LiteResident will not download or install an engine"
            )
        self._process = self._popen(
            [str(candidate), *launch.args],
            cwd=str(launch.cwd) if launch.cwd else None,
            env={**os.environ, **launch.env} if launch.env else None,
        )

    async def stop_owned_process(self) -> None:
        """Terminate only what this backend started, and always forget it."""
        process, self._process = self._process, None
        if process is None:
            return
        timeout = (
            self.config.launch.shutdown_timeout_seconds if self.config.launch else 15.0
        )
        await asyncio.to_thread(_terminate, process, timeout)

    async def close(self) -> None:
        await self.stop_owned_process()
        close = getattr(self._inner, "close", None)
        if close is not None:
            await close()


def _default_popen(argv: list[str], *, cwd: str | None, env: dict[str, str] | None) -> Any:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    return subprocess.Popen(  # noqa: S603 - the path is checked, and no shell is involved
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )


def _terminate(process: Any, timeout: float) -> None:
    if getattr(process, "poll", lambda: None)() is not None:
        return
    process.terminate()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if getattr(process, "poll", lambda: None)() is not None:
            return
        time.sleep(0.1)
    process.kill()
    process.wait(timeout=timeout)
