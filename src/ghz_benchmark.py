"""Part 1: GHZ-state statevector benchmark, CPU (``qpp-cpu``) vs GPU (``nvidia``).

Usage::

    python -m src.ghz_benchmark                 # n = 20..30, both targets if a GPU exists
    python -m src.ghz_benchmark --quick         # tiny CPU-only run (< 2 min)
    python -m src.ghz_benchmark --max-qubits 27 # cap the sweep (rows already in the CSV are reused)
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from . import common

common.quiet_cudaq_warnings()
import cudaq  # noqa: E402

CSV_FIELDS = ["target", "n", "median_s", "std_s", "est_mem_gb"]
SHOTS = 1000
CPU_TARGET, GPU_TARGET = "qpp-cpu", "nvidia"
# qpp-cpu is a double-precision simulator; the GPU target is run in fp32 by default.
TARGET_PRECISION = {CPU_TARGET: "fp64", GPU_TARGET: "fp32"}


@cudaq.kernel
def ghz(n: int):
    """Prepare an n-qubit GHZ state (|0...0> + |1...1>)/sqrt(2) and measure all qubits."""
    q = cudaq.qvector(n)
    h(q[0])
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])
    mz(q)


@dataclass(frozen=True)
class BenchRow:
    """One benchmark data point (matches ``results/ghz_benchmark.csv``)."""

    target: str
    n: int
    median_s: float
    std_s: float
    est_mem_gb: float


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #
def check_ghz_correctness(n: int = 8, shots: int = 2000, tol: float = 0.05, seed: int = 7) -> dict[str, int]:
    """Sample the GHZ circuit and assert only all-0 / all-1 appear, each ~50%.

    Returns the measured counts. Raises ``AssertionError`` on failure.
    """
    cudaq.set_random_seed(seed)
    counts = dict(cudaq.sample(ghz, n, shots_count=shots).items())
    allowed = {"0" * n, "1" * n}
    assert set(counts) <= allowed, f"unexpected bitstrings: {sorted(set(counts) - allowed)[:5]}"
    for bits in allowed:
        frac = counts.get(bits, 0) / shots
        assert abs(frac - 0.5) <= tol, f"{bits} frequency {frac:.3f} not within {tol} of 0.5"
    return counts


# --------------------------------------------------------------------------- #
# Target handling
# --------------------------------------------------------------------------- #
def gpu_unavailable_reason() -> Optional[str]:
    """None if the ``nvidia`` target can be used, otherwise a human-readable reason."""
    if common.detect_gpu() is None:
        return "no NVIDIA GPU detected (nvidia-smi missing or reports no device)"
    try:
        cudaq.set_target(GPU_TARGET, option="fp32")
    except Exception as exc:  # CUDA-Q raises RuntimeError; keep broad so we skip, not crash
        return f"CUDA-Q cannot load the 'nvidia' target: {exc}"
    finally:
        cudaq.set_target(CPU_TARGET)
    return None


def set_target(target: str, gpu_precision: str) -> None:
    """Activate a CUDA-Q target (``nvidia`` with the requested precision)."""
    if target == GPU_TARGET:
        cudaq.set_target(GPU_TARGET, option=gpu_precision)
    else:
        cudaq.set_target(target)


def available_bytes_for(target: str) -> Optional[int]:
    """Memory pool that bounds the statevector for ``target`` (VRAM for GPU, RAM for CPU)."""
    if target == GPU_TARGET:
        gpu = common.detect_gpu()
        return gpu.free_bytes if gpu else None
    return common.available_ram_bytes()


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
def time_ghz(n: int, shots: int = SHOTS) -> float:
    """Wall-clock seconds for one ``cudaq.sample`` of the GHZ kernel."""
    start = time.perf_counter()
    cudaq.sample(ghz, n, shots_count=shots)
    return time.perf_counter() - start


def benchmark_point(n: int, warmups: int = 1, repeats: int = 5) -> tuple[float, float]:
    """Return (median, sample std-dev) in seconds after ``warmups`` untimed runs."""
    for _ in range(warmups):
        time_ghz(n)
    times = [time_ghz(n) for _ in range(repeats)]
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    return statistics.median(times), std


# --------------------------------------------------------------------------- #
# CSV persistence (resumable)
# --------------------------------------------------------------------------- #
def load_rows(path: Path) -> dict[tuple[str, int], BenchRow]:
    """Load existing results keyed by (target, n); empty dict if the file is absent."""
    rows: dict[tuple[str, int], BenchRow] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                row = BenchRow(r["target"], int(r["n"]), float(r["median_s"]),
                               float(r["std_s"]), float(r["est_mem_gb"]))
                rows[(row.target, row.n)] = row
    return rows


def save_rows(path: Path, rows: Iterable[BenchRow]) -> None:
    """Write rows sorted by (target, n)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(CSV_FIELDS)
        for r in sorted(rows, key=lambda r: (r.target, r.n)):
            writer.writerow([r.target, r.n, f"{r.median_s:.6f}", f"{r.std_s:.6f}", f"{r.est_mem_gb:.6f}"])


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
COLORS = {CPU_TARGET: "#3b6ea5", GPU_TARGET: "#76b900"}
LABELS = {CPU_TARGET: "CPU (qpp-cpu, fp64)", GPU_TARGET: "GPU (nvidia, fp32)"}


def plot_runtime(rows: list[BenchRow], out: Path) -> None:
    """Runtime vs qubit count on a log y-axis, one line per target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for target in (CPU_TARGET, GPU_TARGET):
        pts = sorted((r for r in rows if r.target == target), key=lambda r: r.n)
        if pts:
            ax.errorbar([p.n for p in pts], [p.median_s for p in pts], yerr=[p.std_s for p in pts],
                        marker="o", ms=4, capsize=2, lw=1.8, color=COLORS[target], label=LABELS[target])
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Number of qubits n")
    ax.set_ylabel("Median runtime per run (s, log scale)")
    ax.set_title("GHZ statevector simulation: runtime vs qubits")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def compute_speedups(rows: list[BenchRow]) -> list[tuple[int, float]]:
    """(n, CPU median / GPU median) for every n measured on both targets."""
    cpu = {r.n: r.median_s for r in rows if r.target == CPU_TARGET}
    gpu = {r.n: r.median_s for r in rows if r.target == GPU_TARGET}
    return [(n, cpu[n] / gpu[n]) for n in sorted(cpu.keys() & gpu.keys()) if gpu[n] > 0]


def plot_speedup(rows: list[BenchRow], out: Path) -> bool:
    """Plot CPU/GPU speedup vs n. Returns False (and writes nothing) if no overlap exists."""
    speedups = compute_speedups(rows)
    if not speedups:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ns, vals = zip(*speedups)
    ax.plot(ns, vals, marker="o", lw=1.8, color=COLORS[GPU_TARGET])
    ax.axhline(1.0, ls="--", color="grey", lw=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Number of qubits n")
    ax.set_ylabel("Speedup (CPU time / GPU time)")
    ax.set_title("GPU speedup over CPU, GHZ statevector simulation")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_benchmark(
    n_values: dict[str, list[int]], targets: list[str], out_dir: Path, gpu_precision: str = "fp32",
    warmups: int = 1, repeats: int = 5, force: bool = False,
) -> list[BenchRow]:
    """Run the sweep, reusing rows already in the CSV unless ``force``; returns all rows.

    ``n_values`` maps each target to the qubit counts to measure on it.
    """
    csv_path = out_dir / "ghz_benchmark.csv"
    existing = load_rows(csv_path)
    precision_for = {**TARGET_PRECISION, GPU_TARGET: gpu_precision}
    ran_targets: dict[str, dict] = {}

    for target in targets:
        precision = precision_for[target]
        set_target(target, gpu_precision)
        budget = available_bytes_for(target)
        print(f"\n== target={target} ({precision}) | memory budget "
              f"{common.bytes_to_gib(budget):.2f} GiB ==" if budget else f"\n== target={target} ==")
        for n in n_values[target]:
            need_gib = common.bytes_to_gib(common.estimate_statevector_bytes(n, precision))
            if (target, n) in existing and not force:
                print(f"  n={n:2d}  reuse existing row")
                continue
            if not common.fits_in_memory(n, precision, budget):
                print(f"  n={n:2d}  SKIP: needs ~{need_gib:.2f} GiB, exceeds memory budget")
                continue
            median, std = benchmark_point(n, warmups, repeats)
            existing[(target, n)] = BenchRow(target, n, median, std, need_gib)
            print(f"  n={n:2d}  median {median:9.4f}s  std {std:8.4f}s  (~{need_gib:.2f} GiB)")
            save_rows(csv_path, existing.values())  # persist after every point
            if (target, n + 1) in [(target, m) for m in n_values[target]] and (target, n + 1) not in existing:
                eta = median * 2.2 * (warmups + repeats)  # runtime grows ~2x per added qubit
                if eta > 120:
                    print(f"        next point projected at ~{eta / 60:.1f} min "
                          f"(cap the sweep with --max-cpu-qubits if too slow)")
        ran_targets[target] = {**common.environment_snapshot(), "precision": precision,
                               "shots": SHOTS, "warmups": warmups, "repeats": repeats}
    for target, snap in ran_targets.items():
        common.update_environment_file(f"ghz_{target}", snap, out_dir)
    return list(existing.values())


def build_parser() -> argparse.ArgumentParser:
    """CLI definition."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-qubits", type=int, default=20)
    p.add_argument("--max-qubits", type=int, default=30)
    p.add_argument("--max-cpu-qubits", type=int, default=None,
                   help="cap the CPU sweep separately (qpp-cpu is slow; default: same as --max-qubits)")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--quick", action="store_true", help="reduced CPU-friendly run (n=12..20, 3 repeats)")
    p.add_argument("--cpu-only", action="store_true", help="skip the GPU target even if present")
    p.add_argument("--gpu-precision", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--force", action="store_true", help="re-measure points already in the CSV")
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/ (results/quick/ with --quick)")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or (common.RESULTS_DIR / ("quick" if args.quick else ""))
    if args.quick:
        full, warmups, repeats = list(range(12, 21, 2)), 1, 3
        cpu_cap = 99
    else:
        full = list(range(args.min_qubits, args.max_qubits + 1, args.step))
        warmups, repeats = 1, 5
        cpu_cap = args.max_cpu_qubits if args.max_cpu_qubits is not None else args.max_qubits
    n_values = {CPU_TARGET: [n for n in full if n <= cpu_cap], GPU_TARGET: full}

    set_target(CPU_TARGET, "fp32")
    print(f"CUDA-Q {cudaq.__version__}")
    counts = check_ghz_correctness()
    print(f"Correctness check passed (n=8): {counts}")

    targets = [CPU_TARGET]
    if args.cpu_only:
        print("GPU target skipped (--cpu-only).")
    else:
        reason = gpu_unavailable_reason()
        if reason:
            print(f"GPU benchmark SKIPPED: {reason}. Running CPU part only.")
        else:
            targets.append(GPU_TARGET)

    rows = run_benchmark(n_values, targets, out_dir, args.gpu_precision, warmups, repeats, args.force)
    plot_runtime(rows, out_dir / "ghz_benchmark.png")
    if plot_speedup(rows, out_dir / "ghz_speedup.png"):
        print("Wrote ghz_speedup.png")
    else:
        print("No overlapping CPU/GPU measurements yet, so no speedup plot was written.")
    print(f"Results in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
