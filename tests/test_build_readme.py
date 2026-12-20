"""README generator: formatting helpers and GPU/no-GPU branches."""
from pathlib import Path

import pytest

from src import build_readme as br

TEMPLATE = (Path(__file__).resolve().parent.parent / "docs" / "README.template.md").read_text(encoding="utf-8")


def _data(with_gpu: bool) -> dict:
    ghz = [{"target": "qpp-cpu", "n": n, "median_s": 2.0 ** n / 1e5, "std_s": 0.01, "mem_gib": 2.0 ** n * 16 / 1024**3}
           for n in (20, 21, 22)]
    if with_gpu:
        ghz += [{"target": "nvidia", "n": n, "median_s": 0.05, "std_s": 0.001, "mem_gib": 2.0 ** n * 8 / 1024**3}
                for n in (20, 21, 22, 23)]
    summary = {"n_pauli_terms": 15, "n_qubits": 4, "n_parameters": 3, "optimizer": "COBYLA", "n_points": 45,
               "convergence_error_mHa": 4e-12, "convergence_evals": 91, "grid_min_R": 0.75, "grid_min_E": -1.137117,
               "refined_R_eq": 0.7349, "refined_E_min": -1.137306, "max_abs_error_mHa": 1.8e-7,
               "mean_abs_error_mHa": 1e-8}
    pes = [{"R": 0.5, "abs_error_mHa": 1.8e-7}, {"R": 0.6, "abs_error_mHa": 1e-9}]
    snap = {"cpu": "Test CPU", "cpu_threads": 4, "ram_available_gib": 8.0, "gpu": None, "python": "3.12",
            "packages": {"cudaq": "0.17.0", "pyscf": "2.15.1"}, "precision": "fp64"}
    return {"ghz": ghz, "pes": pes, "summary": summary, "env": {"ghz_qpp-cpu": snap, "vqe": {**snap, "target": "qpp-cpu"}}}


def test_fmt_sci():
    assert br.fmt_sci(1.8e-7) == "1.8 × 10⁻⁷"
    assert br.fmt_sci(0.5) == "0.5"
    assert br.fmt_sci(0) == "0"


def test_headline_without_gpu_has_no_speedup():
    h = br.headline(_data(False))
    assert h["max_qubits"] == 22 and not h["has_gpu"] and "speedup" not in h


def test_headline_with_gpu_uses_largest_common_n():
    h = br.headline(_data(True))
    assert h["max_gpu_qubits"] == 23 and h["speedup_n"] == 22
    assert h["speedup"] == pytest.approx((2.0 ** 22 / 1e5) / 0.05)


def test_render_fills_every_placeholder(tmp_path):
    for gpu in (False, True):
        out = br.render(TEMPLATE, _data(gpu), tmp_path)
        assert "{{" not in out


def test_no_gpu_readme_makes_no_gpu_claims(tmp_path):
    out = br.render(TEMPLATE, _data(False), tmp_path)
    assert "GPU results pending" in out
    assert "faster than" not in br.block_resume(br.headline(_data(False)))


def test_gpu_resume_bullet_quotes_measured_speedup(tmp_path):
    bullet = br.block_resume(br.headline(_data(True)))
    assert "up to 23 qubits" in bullet and "faster than CUDA-Q's reference CPU simulator" in bullet and "at n = 22" in bullet


def test_fmt_seconds_uses_milliseconds_for_fast_runs():
    assert br.fmt_seconds(0.001958) == "1.96 ms"
    assert br.fmt_seconds(0.0492) == "49.2 ms"
    assert br.fmt_seconds(0.88) == "880.0 ms"
    assert br.fmt_seconds(45.2) == "45.2 s"


def test_ghz_table_shows_both_precisions_and_no_zero_times(tmp_path):
    table = br.block_ghz_table(_data(True))
    assert "fp32 / fp64" in table and "0.00 s" not in table
    assert "8.0 GiB / 16.0 GiB" not in table  # only n=20..23 in the synthetic data


def test_fmt_pm_uses_one_unit():
    assert br.fmt_pm(9.81, 0.59) == "9.81 ± 0.59 s"
    assert br.fmt_pm(0.001958, 0.000104) == "1.96 ± 0.10 ms"
