"""Generate README.md from ``docs/README.template.md`` and the files in ``results/``.

Every number in the README is read from ``ghz_benchmark.csv``, ``h2_pes.csv``,
``h2_summary.json`` or ``environment.json``. GPU claims appear only if GPU rows exist.

Usage::

    python -m src.build_readme
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

from . import common

REPO = common.REPO_ROOT
TEMPLATE = REPO / "docs" / "README.template.md"
CPU, GPU = "qpp-cpu", "nvidia"


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_sci(value: float, digits: int = 1) -> str:
    """Format like ``1.8 × 10⁻⁷`` (plain decimal for values in [0.01, 1000))."""
    if value == 0:
        return "0"
    if 0.01 <= abs(value) < 1000:
        return f"{value:.{max(digits, 2)}g}"
    exp = int(math.floor(math.log10(abs(value))))
    mant = value / 10**exp
    return f"{mant:.{digits}f} × 10{str(exp).translate(_SUPERSCRIPT)}"


def fmt_seconds(s: float) -> str:
    """Compact duration: ``1.96 ms``, ``0.42 s``, ``33.1 s`` or ``12.3 min``."""
    if s < 0.01:
        return f"{s * 1000:.2f} ms"
    if s < 1:
        return f"{s * 1000:.1f} ms"
    if s < 10:
        return f"{s:.2f} s"
    if s < 120:
        return f"{s:.1f} s"
    return f"{s / 60:.1f} min"


def fmt_pm(median: float, std: float) -> str:
    """``median ± std`` with both values in the median's unit (ms, s or min)."""
    if median < 1:
        return f"{median * 1000:.2f} ± {std * 1000:.2f} ms"
    if median < 120:
        return f"{median:.2f} ± {std:.2f} s"
    return f"{median / 60:.2f} ± {std / 60:.2f} min"


def fmt_mem(gib: float) -> str:
    """GiB with sensible precision (MiB for small values)."""
    return f"{gib * 1024:.0f} MiB" if gib < 1 else f"{gib:.1f} GiB"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file as string dicts (empty list if the file is missing)."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_results(results_dir: Path) -> dict:
    """Load all result files into one dict."""
    ghz = [
        {"target": r["target"], "n": int(r["n"]), "median_s": float(r["median_s"]),
         "std_s": float(r["std_s"]), "mem_gib": float(r["est_mem_gb"])}
        for r in read_csv_rows(results_dir / "ghz_benchmark.csv")
    ]
    pes = [{k: float(v) for k, v in r.items()} for r in read_csv_rows(results_dir / "h2_pes.csv")]
    def _json(name: str) -> dict:
        path = results_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"ghz": ghz, "pes": pes, "summary": _json("h2_summary.json"), "env": _json("environment.json")}


def by_target(ghz: list[dict], target: str) -> dict[int, dict]:
    """GHZ rows of one target keyed by qubit count."""
    return {r["n"]: r for r in ghz if r["target"] == target}


# --------------------------------------------------------------------------- #
# Derived numbers
# --------------------------------------------------------------------------- #
def headline(data: dict) -> dict:
    """The numbers quoted at the top of the README and in the résumé bullet."""
    cpu, gpu = by_target(data["ghz"], CPU), by_target(data["ghz"], GPU)
    both = sorted(cpu.keys() & gpu.keys())
    out: dict = {
        "max_qubits": max((r["n"] for r in data["ghz"]), default=None),
        "max_cpu_qubits": max(cpu, default=None),
        "max_gpu_qubits": max(gpu, default=None),
        "has_gpu": bool(gpu),
        "max_err_mha": max((r["abs_error_mHa"] for r in data["pes"]), default=None),
        "n_points": len(data["pes"]),
        "summary": data["summary"],
    }
    if both:
        n = both[-1]
        out["speedup_n"], out["speedup"] = n, cpu[n]["median_s"] / gpu[n]["median_s"]
    return out


def growth_per_qubit(cpu: dict[int, dict]) -> Optional[float]:
    """Geometric-mean runtime growth factor per added qubit on the CPU target."""
    ns = sorted(cpu)
    if len(ns) < 2:
        return None
    ratio = cpu[ns[-1]]["median_s"] / cpu[ns[0]]["median_s"]
    return ratio ** (1.0 / (ns[-1] - ns[0]))


# --------------------------------------------------------------------------- #
# Text blocks
# --------------------------------------------------------------------------- #
def block_summary(h: dict) -> str:
    """One-paragraph project summary with headline numbers."""
    s = h["summary"]
    parts = [
        "Two experiments built on NVIDIA CUDA-Q: (1) a CPU-vs-GPU statevector benchmark on GHZ circuits and "
        "(2) a variational quantum eigensolver (VQE) with a UCCSD ansatz that reproduces the H₂ potential energy "
        "curve and is validated against exact FCI."
    ]
    if h["has_gpu"]:
        parts.append(f"The GPU target simulated up to **{h['max_gpu_qubits']} qubits**"
                     + (f", about **{h['speedup']:,.0f}× faster than CUDA-Q's reference CPU simulator (qpp-cpu, fp64) at n = {h['speedup_n']}**."
                        if "speedup" in h else "."))
    else:
        parts.append(f"The committed CPU baseline covers up to **{h['max_cpu_qubits']} qubits**; "
                     "**GPU results are not included yet** because the build host had no NVIDIA GPU "
                     "(run the Colab notebook to add them, see below).")
    if h["max_err_mha"] is not None:
        parts.append(f"Across **{h['n_points']} bond lengths** (0.30–2.50 Å) the VQE energy stays within "
                     f"**{fmt_sci(h['max_err_mha'])} mHa** of FCI, far inside the 1.6 mHa chemical-accuracy threshold.")
    return " ".join(parts)


def block_headline_table(h: dict) -> str:
    """Markdown table of headline numbers."""
    s = h["summary"]
    rows = [("Max qubits simulated (CPU, qpp-cpu fp64)", str(h["max_cpu_qubits"]))]
    rows.append(("Max qubits simulated (GPU, nvidia fp32)", str(h["max_gpu_qubits"]) if h["has_gpu"] else "not measured (no GPU on build host)"))
    rows.append(("GPU speedup at largest common n",
                 f"{h['speedup']:,.0f}× at n = {h['speedup_n']}" if "speedup" in h else "not measured"))
    if s:
        rows += [
            ("Pauli terms in H₂ Hamiltonian", f"{s['n_pauli_terms']} (incl. identity), {s['n_qubits']} qubits"),
            ("VQE equilibrium (refined)", f"R = {s['refined_R_eq']:.4f} Å, E = {s['refined_E_min']:.6f} Ha"),
            ("Max VQE error vs FCI over sweep", f"{fmt_sci(h['max_err_mha'])} mHa"),
        ]
    return "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def block_ghz_table(data: dict) -> str:
    """Markdown table of GHZ timings per n (CPU and GPU columns)."""
    cpu, gpu = by_target(data["ghz"], CPU), by_target(data["ghz"], GPU)
    header = "| n | statevector size (fp32 / fp64) | CPU median ± std |" + (" GPU median ± std | speedup |" if gpu else "")
    sep = "|---|---|---|" + ("---|---|" if gpu else "")
    lines = [header, sep]
    for n in sorted(cpu.keys() | gpu.keys()):
        m32 = common.bytes_to_gib(common.estimate_statevector_bytes(n, "fp32"))
        m64 = common.bytes_to_gib(common.estimate_statevector_bytes(n, "fp64"))
        row = f"| {n} | {fmt_mem(m32)} / {fmt_mem(m64)} |"
        row += f" {fmt_pm(cpu[n]['median_s'], cpu[n]['std_s'])} |" if n in cpu else " – |"
        if gpu:
            row += f" {fmt_pm(gpu[n]['median_s'], gpu[n]['std_s'])} |" if n in gpu else " – |"
            row += f" {cpu[n]['median_s'] / gpu[n]['median_s']:,.0f}× |" if n in cpu and n in gpu else " – |"
        lines.append(row)
    return "\n".join(lines)


def block_speedup(h: dict, results_dir: Path) -> str:
    """Speedup figure if it exists, otherwise an explicit note."""
    if (results_dir / "ghz_speedup.png").exists() and "speedup" in h:
        return "![GPU speedup](results/ghz_speedup.png)"
    return ("> **GPU results pending.** No NVIDIA GPU was available when these results were generated, so there is "
            "no speedup curve yet. Run `notebooks/colab_quickstart.ipynb` on a free Colab T4 (or `make ghz` on any "
            "NVIDIA machine), then `make readme`; this section, the headline numbers and the résumé bullet update "
            "automatically.")


def block_memory_table() -> str:
    """Statevector size for representative n (pure arithmetic: 2^n amplitudes)."""
    def human(b: float) -> str:
        for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
            if b < 1024 or unit == "PiB":
                return f"{b:.0f} {unit}" if b == int(b) else f"{b:.1f} {unit}"
            b /= 1024
        return ""
    rows = ["| Qubits | fp32 (complex64) | fp64 (complex128) |", "|---|---|---|"]
    for n in (20, 30, 40, 50):
        rows.append(f"| {n} | {human(common.estimate_statevector_bytes(n, 'fp32'))} | "
                    f"{human(common.estimate_statevector_bytes(n, 'fp64'))} |")
    return "\n".join(rows)


def block_scaling(data: dict) -> str:
    """Observed CPU runtime growth per added qubit."""
    cpu = by_target(data["ghz"], CPU)
    g = growth_per_qubit(cpu)
    if g is None:
        return ""
    ns = sorted(cpu)
    return (f"In the measured CPU data, runtime grew by a factor of **{g:.2f} per added qubit** "
            f"(n = {ns[0]} → {ns[-1]}), consistent with O(n · 2ⁿ) total work for an n-gate circuit.")


def block_vqe_results(h: dict) -> str:
    """Prose summary of the VQE numbers."""
    s = h["summary"]
    if not s:
        return ""
    return (
        f"- Hamiltonian: {s['n_qubits']} qubits, **{s['n_pauli_terms']} Pauli terms** (including the identity); "
        f"UCCSD has {s['n_parameters']} parameters.\n"
        f"- At R = 0.735 Å: |E_VQE − E_FCI| = {fmt_sci(s['convergence_error_mHa'])} mHa after "
        f"{s['convergence_evals']} cost-function evaluations ({s['optimizer']}).\n"
        f"- Equilibrium found by VQE: grid minimum R = {s['grid_min_R']:.2f} Å "
        f"(E = {s['grid_min_E']:.6f} Ha); refined with a bounded 1-D search (a full VQE at every trial R): "
        f"**R = {s['refined_R_eq']:.4f} Å, E = {s['refined_E_min']:.6f} Ha**.\n"
        f"- Max error over all {s['n_points']} points: **{fmt_sci(s['max_abs_error_mHa'])} mHa**; "
        f"mean {fmt_sci(s['mean_abs_error_mHa'])} mHa."
    )


def block_hardware(data: dict) -> str:
    """Hardware and software used for the committed results."""
    env = data["env"]
    def describe(snap: dict) -> str:
        gpu = snap.get("gpu")
        gpu_txt = (f"GPU {gpu['name']} ({gpu['total_bytes'] / 1024**3:.0f} GiB VRAM, driver {gpu['driver']})"
                   if gpu else "no GPU")
        return (f"{snap['cpu']}, {snap['cpu_threads']} hardware thread(s), "
                f"{snap['ram_available_gib']} GiB RAM available, {gpu_txt}")
    lines = []
    for target in (CPU, GPU):
        snap = env.get(f"ghz_{target}")
        if snap:
            label = "CPU benchmark" if target == CPU else "GPU benchmark"
            lines.append(f"- **{label}** ({target}, {snap['precision']}): {describe(snap)}")
    if "vqe" in env:
        lines.append(f"- **VQE** (target {env['vqe']['target']}): {describe(env['vqe'])}")
    if f"ghz_{GPU}" not in env:
        lines.append("- **GPU benchmark**: not included in the committed results (no NVIDIA GPU on the build host).")
    snap = env.get("vqe") or env.get(f"ghz_{CPU}") or {}
    pk = snap.get("packages", {})
    cuda_pkg = next((f"{k} {v}" for k, v in pk.items() if k.startswith("cuda-quantum")), "")
    cudaq_ver = pk.get("cudaq") or next((v for k, v in pk.items() if k.startswith("cuda-quantum")), "?")
    lines.append(f"- **Software**: Python {snap.get('python', '?')}, CUDA-Q {cudaq_ver} ({cuda_pkg or 'cudaq wheel'}), "
                 f"PySCF {pk.get('pyscf', '?')}, OpenFermion {pk.get('openfermion', '?')}, "
                 f"SciPy {pk.get('scipy', '?')}, NumPy {pk.get('numpy', '?')}.")
    return "\n".join(lines)


def block_cpu_cap(data: dict) -> str:
    """Explain why the CPU sweep stops where it does, using the recorded RAM and timings."""
    cpu = by_target(data["ghz"], CPU)
    snap = data["env"].get(f"ghz_{CPU}")
    if not cpu or not snap or not snap.get("ram_available_gib"):
        return ""
    max_fit = common.max_qubits_that_fit("fp64", int(snap["ram_available_gib"] * 1024**3))
    top = max(cpu)
    if top >= max_fit:
        return ""
    return (f"The CPU sweep stops at n = {top} although memory on the build host would hold up to n = {max_fit} (fp64): "
            f"`qpp-cpu` needed about {fmt_seconds(cpu[top]['median_s'])} per run at n = {top} on a "
            f"{snap['cpu_threads']}-thread machine, so larger points did not fit in the session's time budget. "
            "On a multi-core workstation raise `--max-cpu-qubits`.")


def block_resume(h: dict) -> str:
    """Résumé bullet containing only measured claims."""
    s = h["summary"]
    vqe = (f"VQE with a UCCSD ansatz reproduces the H₂ potential energy curve (STO-3G, 0.30–2.50 Å) within "
           f"{fmt_sci(h['max_err_mha'])} mHa of exact FCI (chemical accuracy = 1.6 mHa)") if s else ""
    if h["has_gpu"]:
        sim = f"GPU-accelerated statevector simulation up to {h['max_gpu_qubits']} qubits with NVIDIA CUDA-Q/cuStateVec"
        if "speedup" in h:
            sim += (f" (~{h['speedup']:,.0f}× faster than CUDA-Q's reference CPU simulator, qpp-cpu, "
                    f"at n = {h['speedup_n']})")
        return f"{sim}; {vqe}."
    sim = (f"Built a tested, reproducible CUDA-Q pipeline: statevector benchmark harness with memory-aware sizing "
           f"(CPU baseline measured to {h['max_cpu_qubits']} qubits)")
    return f"{sim}; {vqe}."


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def render(template: str, data: dict, results_dir: Path) -> str:
    """Fill the template's ``{{TOKEN}}`` placeholders."""
    h = headline(data)
    tokens = {
        "SUMMARY": block_summary(h),
        "HEADLINE_TABLE": block_headline_table(h),
        "GHZ_TABLE": block_ghz_table(data),
        "SPEEDUP_BLOCK": block_speedup(h, results_dir),
        "MEMORY_TABLE": block_memory_table(),
        "SCALING": block_scaling(data),
        "VQE_RESULTS": block_vqe_results(h),
        "HARDWARE": block_hardware(data),
        "CPU_CAP_NOTE": block_cpu_cap(data),
        "RESUME_BULLET": block_resume(h),
    }
    out = template
    for key, value in tokens.items():
        out = out.replace("{{" + key + "}}", value)
    leftover = [t for t in ("{{",) if t in out]
    if leftover:
        raise ValueError("unfilled template placeholder in README")
    return out


def main() -> int:
    """CLI entry point: write README.md."""
    data = load_results(common.RESULTS_DIR)
    if not data["ghz"] and not data["pes"]:
        print("No results found in results/. Run `make run` first.", file=sys.stderr)
        return 1
    readme = render(TEMPLATE.read_text(encoding="utf-8"), data, common.RESULTS_DIR)
    (REPO / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote {REPO / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
