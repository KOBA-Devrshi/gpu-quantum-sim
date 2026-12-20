"""Unit tests for the statevector memory estimator (no CUDA-Q needed)."""
import pytest

from src import common

GIB = 1024**3


def test_fp32_uses_8_bytes_per_amplitude():
    assert common.estimate_statevector_bytes(20, "fp32") == (2**20) * 8


def test_fp64_uses_16_bytes_per_amplitude():
    assert common.estimate_statevector_bytes(20, "fp64") == (2**20) * 16


def test_known_sizes_in_gib():
    assert common.bytes_to_gib(common.estimate_statevector_bytes(30, "fp32")) == pytest.approx(8.0)
    assert common.bytes_to_gib(common.estimate_statevector_bytes(30, "fp64")) == pytest.approx(16.0)


def test_each_extra_qubit_doubles_memory():
    for n in range(1, 30):
        assert common.estimate_statevector_bytes(n + 1, "fp64") == 2 * common.estimate_statevector_bytes(n, "fp64")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        common.estimate_statevector_bytes(-1, "fp32")
    with pytest.raises(ValueError):
        common.estimate_statevector_bytes(10, "fp16")


def test_fits_in_memory_respects_headroom():
    # 8 GiB statevector (30 qubits, fp32) against a 16 GiB pool at 85% headroom: fits.
    assert common.fits_in_memory(30, "fp32", 16 * GIB)
    # ...but not against a 9 GiB pool (0.85 * 9 = 7.65 GiB < 8 GiB).
    assert not common.fits_in_memory(30, "fp32", 9 * GIB)


def test_unknown_memory_means_skip():
    assert not common.fits_in_memory(10, "fp32", None)


def test_max_qubits_that_fit():
    # Colab T4: ~15 GiB VRAM -> 30 qubits in fp32, 29 in fp64.
    assert common.max_qubits_that_fit("fp32", 15 * GIB) == 30
    assert common.max_qubits_that_fit("fp64", 15 * GIB) == 29
