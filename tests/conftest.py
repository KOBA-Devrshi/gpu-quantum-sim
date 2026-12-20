"""Pytest setup: silence CUDA-Q warnings and pin the CPU simulator for determinism."""
import warnings

import pytest

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(autouse=True, scope="session")
def _cpu_target() -> None:
    """Run every test on the always-available CPU target."""
    import cudaq

    cudaq.set_target("qpp-cpu")
