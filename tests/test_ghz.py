"""GHZ kernel correctness and benchmark plumbing."""
import pytest

from src import ghz_benchmark as gb


def test_ghz_only_all_zero_and_all_one():
    n, shots = 8, 4000
    import cudaq

    cudaq.set_random_seed(123)
    counts = dict(cudaq.sample(gb.ghz, n, shots_count=shots).items())
    assert set(counts) <= {"0" * n, "1" * n}
    for bits in ("0" * n, "1" * n):
        assert counts.get(bits, 0) / shots == pytest.approx(0.5, abs=0.05)


def test_builtin_correctness_check_passes():
    counts = gb.check_ghz_correctness(n=6)
    assert sum(counts.values()) == 2000


def test_csv_roundtrip_and_speedup(tmp_path):
    rows = [gb.BenchRow("qpp-cpu", 20, 8.0, 0.1, 0.0156), gb.BenchRow("nvidia", 20, 0.5, 0.01, 0.0078),
            gb.BenchRow("qpp-cpu", 21, 16.0, 0.2, 0.0312)]
    path = tmp_path / "ghz.csv"
    gb.save_rows(path, rows)
    loaded = gb.load_rows(path)
    assert set(loaded) == {("qpp-cpu", 20), ("nvidia", 20), ("qpp-cpu", 21)}
    # Speedup is only defined where both targets were measured.
    assert gb.compute_speedups(list(loaded.values())) == [(20, pytest.approx(16.0))]


def test_speedup_plot_skipped_without_gpu_rows(tmp_path):
    rows = [gb.BenchRow("qpp-cpu", 20, 8.0, 0.1, 0.0156)]
    assert gb.plot_speedup(rows, tmp_path / "s.png") is False
    assert not (tmp_path / "s.png").exists()


def test_oversized_points_are_skipped_not_crashed():
    from src import common

    # A 40-qubit fp64 state needs 16 TiB; it must be reported as not fitting.
    assert not common.fits_in_memory(40, "fp64", common.available_ram_bytes())
