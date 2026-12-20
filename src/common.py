"""Shared helpers: hardware detection, statevector memory estimation, run metadata.

Nothing in this module imports ``cudaq`` so it stays cheap to import and easy to
unit-test on machines without CUDA-Q or a GPU.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import warnings
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Optional

GIB = 1024**3
BYTES_PER_AMPLITUDE = {"fp32": 8, "fp64": 16}  # complex64 / complex128
DEFAULT_HEADROOM = 0.85  # only plan to use this fraction of free memory
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def quiet_cudaq_warnings() -> None:
    """Silence CUDA-Q's FutureWarning banners so CLI output stays readable."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)


# --------------------------------------------------------------------------- #
# Memory estimation
# --------------------------------------------------------------------------- #
def estimate_statevector_bytes(n_qubits: int, precision: str = "fp64") -> int:
    """Bytes needed to hold a dense statevector of ``n_qubits`` qubits.

    The state has 2**n complex amplitudes: 8 bytes each in fp32 (complex64) or
    16 bytes each in fp64 (complex128).
    """
    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative")
    try:
        per_amp = BYTES_PER_AMPLITUDE[precision]
    except KeyError as exc:
        raise ValueError(f"precision must be one of {sorted(BYTES_PER_AMPLITUDE)}") from exc
    return (2**n_qubits) * per_amp


def bytes_to_gib(n_bytes: float) -> float:
    """Convert bytes to GiB (2**30 bytes)."""
    return n_bytes / GIB


def fits_in_memory(
    n_qubits: int, precision: str, available_bytes: Optional[int], headroom: float = DEFAULT_HEADROOM
) -> bool:
    """True if the statevector fits within ``headroom`` x ``available_bytes``.

    ``available_bytes=None`` (unknown) is treated as "does not fit" so callers skip
    rather than risk an out-of-memory crash.
    """
    if available_bytes is None:
        return False
    return estimate_statevector_bytes(n_qubits, precision) <= headroom * available_bytes


def max_qubits_that_fit(
    precision: str, available_bytes: Optional[int], headroom: float = DEFAULT_HEADROOM
) -> int:
    """Largest n whose statevector fits (0 if nothing fits)."""
    n = 0
    while fits_in_memory(n + 1, precision, available_bytes, headroom):
        n += 1
    return n


# --------------------------------------------------------------------------- #
# Hardware detection
# --------------------------------------------------------------------------- #
def available_ram_bytes() -> Optional[int]:
    """Available host RAM in bytes, respecting container (cgroup) limits."""
    candidates: list[int] = []
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text(encoding="utf-8").strip()
            if raw.isdigit() and int(raw) < 2**60:
                candidates.append(int(raw))
        except OSError:
            pass
    if not candidates:
        try:
            candidates.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            return None
    return min(candidates)


@dataclass(frozen=True)
class GpuInfo:
    """Minimal description of the first NVIDIA GPU."""

    name: str
    total_bytes: int
    free_bytes: int
    driver: str


def detect_gpu() -> Optional[GpuInfo]:
    """Return info for the first NVIDIA GPU via ``nvidia-smi``, or None."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip().splitlines()
        name, total, free, driver = [s.strip() for s in out[0].split(",")]
        return GpuInfo(name, int(float(total)) * 1024**2, int(float(free)) * 1024**2, driver)
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


def cpu_model() -> str:
    """Human-readable CPU model string."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def package_versions() -> dict[str, str]:
    """Installed versions of the packages this project depends on."""
    names = ["cudaq", "cuda-quantum-cu12", "cuda-quantum-cu13", "numpy", "scipy",
             "matplotlib", "pyscf", "openfermion", "openfermionpyscf"]
    found: dict[str, str] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def environment_snapshot() -> dict:
    """Describe the host: CPU, RAM, GPU, Python and library versions."""
    ram = available_ram_bytes()
    gpu = detect_gpu()
    return {
        "cpu": cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_available_gib": round(bytes_to_gib(ram), 2) if ram else None,
        "gpu": asdict(gpu) if gpu else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
    }


def update_environment_file(section: str, payload: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Merge ``payload`` under ``section`` in ``results/environment.json``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "environment.json"
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data[section] = payload
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
