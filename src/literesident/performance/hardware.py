# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Read-only hardware inventory and acceleration capability reporting."""

import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict

CommandRunner = Callable[[list[str], float], str]


class CpuInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    physical_cores: int
    logical_cores: int
    max_frequency_mhz: float | None = None
    current_frequency_mhz: float | None = None


class MemoryModuleInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capacity_gb: float
    speed_mt_s: int | None = None
    manufacturer: str | None = None
    part_number: str | None = None


class StorageDeviceInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    media_type: str | None = None
    bus_type: str | None = None
    size_gb: float | None = None


class GraphicsDeviceInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    memory_gb: float | None = None
    driver_version: str | None = None


class AccelerationCapability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    usable_device_reported: bool
    evidence: str

    @property
    def backend_name(self) -> str:
        return self.backend


class HardwareReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform: str
    cpu: CpuInfo
    total_ram_gb: float
    memory_modules: tuple[MemoryModuleInfo, ...] = ()
    storage: tuple[StorageDeviceInfo, ...] = ()
    graphics: tuple[GraphicsDeviceInfo, ...] = ()
    npu_devices: tuple[str, ...] = ()
    llama_cpp_executable: str | None = None
    llama_cpp_version: str | None = None
    llama_cpp_available_devices: tuple[str, ...] = ()
    acceleration: tuple[AccelerationCapability, ...] = ()
    acceleration_evidence: str = ""
    thermal_sensors: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def as_markdown(self) -> str:
        lines = [
            "# Hardware capability report",
            "",
            f"- Platform: {self.platform}",
            f"- CPU: {self.cpu.name}",
            f"- CPU cores: {self.cpu.physical_cores} physical / {self.cpu.logical_cores} logical",
            f"- CPU clock ceiling: {self.cpu.max_frequency_mhz or 'unavailable'} MHz",
            f"- RAM: {self.total_ram_gb:.2f} GiB",
        ]
        if self.memory_modules:
            modules = ", ".join(
                f"{item.capacity_gb:.2f} GiB"
                f"{f' @ {item.speed_mt_s} MT/s' if item.speed_mt_s else ''}"
                for item in self.memory_modules
            )
            lines.append(f"- Memory modules: {modules}")
        if self.storage:
            lines.append(
                "- Storage: "
                + "; ".join(
                    f"{item.name} ({item.media_type or 'type unknown'}, "
                    f"{item.bus_type or 'bus unknown'}, "
                    f"{item.size_gb:.1f} GiB)" if item.size_gb else
                    f"{item.name} ({item.media_type or 'type unknown'})"
                    for item in self.storage
                )
            )
        if self.graphics:
            lines.append(
                "- Graphics: "
                + "; ".join(
                    f"{item.name}"
                    f"{f' ({item.memory_gb:.2f} GiB)' if item.memory_gb else ''}"
                    for item in self.graphics
                )
            )
        lines.append(f"- NPU devices: {', '.join(self.npu_devices) or 'none detected'}")
        lines.append(f"- llama.cpp: {self.llama_cpp_version or 'not probed'}")
        lines.append(
            "- llama.cpp devices: "
            f"{', '.join(self.llama_cpp_available_devices) or 'none reported'}"
        )
        if self.acceleration:
            lines.append("")
            lines.append("## Acceleration capability")
            for item in self.acceleration:
                lines.append(
                    f"- {item.backend}: usable device "
                    f"{'reported' if item.usable_device_reported else 'not reported'} - "
                    f"{item.evidence}"
                )
        if self.acceleration_evidence:
            lines.append(f"- Evidence: {self.acceleration_evidence}")
        lines.append(f"- Thermal sensors: {', '.join(self.thermal_sensors) or 'not exposed'}")
        if self.limitations:
            lines.append("")
            lines.append("## Limits")
            lines.extend(f"- {item}" for item in self.limitations)
        return "\n".join(lines) + "\n"


def _default_runner(command: list[str], timeout: float) -> str:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=creationflags,
    )
    return (completed.stdout or "") + (completed.stderr or "")


def _powershell_json(script: str, runner: CommandRunner) -> Any:
    if sys.platform != "win32":
        return None
    try:
        output = runner(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            20.0,
        )
        text = output.strip().lstrip("\ufeff")
        return json.loads(text) if text else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _as_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _text(value: Any) -> str | None:
    return str(value).strip() if value not in (None, "") else None


def _gib(value: Any) -> float | None:
    number = _float(value)
    return number / 1024**3 if number is not None else None


class HardwareProfiler:
    def __init__(
        self,
        *,
        runner: CommandRunner | None = None,
        psutil_module: Any = psutil,
        platform_module: Any = platform,
    ) -> None:
        self._runner = runner or _default_runner
        self._psutil = psutil_module
        self._platform = platform_module

    def profile(
        self,
        *,
        llama_executable: Path | None = None,
        probe_llama: bool = True,
        probe_ollama: bool = True,
    ) -> HardwareReport:
        cpu_raw = _as_list(
            _powershell_json(
                "Get-CimInstance Win32_Processor | "
                "Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,"
                "MaxClockSpeed,CurrentClockSpeed | ConvertTo-Json",
                self._runner,
            )
        )
        memory_raw = _as_list(
            _powershell_json(
                "Get-CimInstance Win32_PhysicalMemory | "
                "Select-Object Capacity,Speed,Manufacturer,PartNumber | ConvertTo-Json",
                self._runner,
            )
        )
        storage_raw = _as_list(
            _powershell_json(
                "Get-PhysicalDisk | "
                "Select-Object FriendlyName,MediaType,BusType,Size | ConvertTo-Json",
                self._runner,
            )
        )
        graphics_raw = _as_list(
            _powershell_json(
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json",
                self._runner,
            )
        )
        npu_raw = _as_list(
            _powershell_json(
                "Get-CimInstance Win32_PnPEntity | "
                "Where-Object { $_.Name -match 'NPU|Neural|AI Boost' } | "
                "Select-Object Name | ConvertTo-Json",
                self._runner,
            )
        )

        cpu_name = (
            _text(cpu_raw[0].get("Name")) if cpu_raw else None
        ) or self._platform.processor() or "unknown CPU"
        physical = (
            _int(cpu_raw[0].get("NumberOfCores")) if cpu_raw else None
        ) or self._psutil.cpu_count(logical=False) or 1
        logical = (
            _int(cpu_raw[0].get("NumberOfLogicalProcessors")) if cpu_raw else None
        ) or self._psutil.cpu_count(logical=True) or physical
        max_freq = _float(cpu_raw[0].get("MaxClockSpeed")) if cpu_raw else None
        current = None
        try:
            frequency = self._psutil.cpu_freq(percpu=False)
            current = frequency.current if frequency else None
        except (AttributeError, NotImplementedError):
            current = None
        cpu = CpuInfo(
            name=cpu_name,
            physical_cores=physical,
            logical_cores=logical,
            max_frequency_mhz=max_freq,
            current_frequency_mhz=current,
        )

        modules = tuple(
            MemoryModuleInfo(
                capacity_gb=_gib(item.get("Capacity")) or 0.0,
                speed_mt_s=_int(item.get("Speed")),
                manufacturer=_text(item.get("Manufacturer")),
                part_number=_text(item.get("PartNumber")),
            )
            for item in memory_raw
            if _gib(item.get("Capacity"))
        )
        storage = tuple(
            StorageDeviceInfo(
                name=_text(item.get("FriendlyName")) or "unknown disk",
                media_type=_text(item.get("MediaType")),
                bus_type=_text(item.get("BusType")),
                size_gb=_gib(item.get("Size")),
            )
            for item in storage_raw
        )
        graphics = tuple(
            GraphicsDeviceInfo(
                name=_text(item.get("Name")) or "unknown graphics device",
                memory_gb=_gib(item.get("AdapterRAM")),
                driver_version=_text(item.get("DriverVersion")),
            )
            for item in graphics_raw
        )
        npu_devices = tuple(
            dict.fromkeys(
                name
                for item in npu_raw
                if (name := _text(item.get("Name"))) is not None
            )
        )
        thermal_sensors = self._thermal_sensors()

        llama_version: str | None = None
        devices: tuple[str, ...] = ()
        acceleration: tuple[AccelerationCapability, ...] = ()
        acceleration_evidence = ""
        if probe_llama and llama_executable is not None and llama_executable.is_file():
            version_output = self._run([str(llama_executable), "--version"])
            llama_version = next(
                (line.strip() for line in version_output.splitlines() if line.strip()),
                None,
            )
            devices_output = self._run([str(llama_executable), "--list-devices"])
            devices = tuple(
                dict.fromkeys(
                    line.strip().removeprefix("-").strip()
                    for line in devices_output.splitlines()
                    if line.strip()
                    and not line.strip().lower().startswith(("available", "load", "build", "main:"))
                    and line.strip().lower() not in {"(none)", "none"}
                )
            )
            acceleration, acceleration_evidence = self._acceleration(
                devices_output, devices
            )
        else:
            acceleration_evidence = "llama.cpp acceleration was not probed."

        executable = str(llama_executable) if llama_executable is not None else None
        limitations = [
            "A storage-backed page file or RAM disk prevents allocation failures; it does "
            "not add RAM bandwidth or GPU-class compute.",
        ]
        if not any(item.usable_device_reported for item in acceleration):
            limitations.append(
                "No usable GPU/NPU acceleration device was reported by the native runtime; "
                "the measured path is CPU-only."
            )
        if not thermal_sensors:
            limitations.append(
                "Windows did not expose CPU temperature through psutil; thermal throttling "
                "can only be inferred from sustained frequency loss."
            )
        if probe_ollama:
            ollama = shutil.which("ollama")
            if ollama:
                limitations.append(
                    "Ollama is installed, but its public API does not report which compute "
                    "backend a loaded model is using; that requires a separate controlled load."
                )
            else:
                limitations.append("Ollama was not found on PATH; its acceleration was not probed.")
        return HardwareReport(
            platform=f"{self._platform.system()} {self._platform.release()} "
            f"({self._platform.machine()})",
            cpu=cpu,
            total_ram_gb=self._psutil.virtual_memory().total / 1024**3,
            memory_modules=modules,
            storage=storage,
            graphics=graphics,
            npu_devices=npu_devices,
            llama_cpp_executable=executable,
            llama_cpp_version=llama_version,
            llama_cpp_available_devices=devices,
            acceleration=acceleration,
            acceleration_evidence=acceleration_evidence,
            thermal_sensors=thermal_sensors,
            limitations=tuple(limitations),
        )

    def _run(self, command: list[str]) -> str:
        try:
            return self._runner(command, 20.0)
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _thermal_sensors(self) -> tuple[str, ...]:
        try:
            sensors = self._psutil.sensors_temperatures()
        except (AttributeError, NotImplementedError, OSError):
            return ()
        return tuple(
            f"{group}:{entry.label or 'sensor'}"
            for group, entries in (sensors or {}).items()
            for entry in entries
        )

    @staticmethod
    def _acceleration(
        output: str, devices: tuple[str, ...]
    ) -> tuple[tuple[AccelerationCapability, ...], str]:
        lowered = output.casefold()
        evidence = " ".join(output.split())[:500] or "no device-probe output"
        result = []
        for backend in ("CUDA", "Vulkan", "SYCL", "ROCm", "Metal"):
            mentioned = backend.casefold() in lowered
            device_reported = mentioned and bool(devices)
            result.append(
                AccelerationCapability(
                    backend=backend,
                    usable_device_reported=device_reported,
                    evidence=(
                        "backend named in device probe"
                        if mentioned
                        else "backend not named in device probe"
                    ),
                )
            )
        return tuple(result), evidence