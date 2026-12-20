"""Part 2: VQE with a UCCSD ansatz for H2 (STO-3G), validated against exact FCI.

Usage::

    python -m src.h2_vqe            # full sweep R = 0.30..2.50 A in 0.05 A steps
    python -m src.h2_vqe --quick    # coarse sweep, finishes in well under 2 minutes on CPU
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from . import common

common.quiet_cudaq_warnings()
import cudaq  # noqa: E402

N_ELECTRONS, N_QUBITS = 2, 4
R_EQ_REFERENCE = 0.735  # A, textbook STO-3G H2 equilibrium
HARTREE_TO_MHA = 1000.0
CHEMICAL_ACCURACY_MHA = 1.6
ERROR_FLOOR_MHA = 1e-12  # plotting floor for log axes (statevector round-off level)
CSV_FIELDS = ["R", "E_vqe", "E_fci", "E_hf", "abs_error_mHa"]


# --------------------------------------------------------------------------- #
# Hamiltonian
# --------------------------------------------------------------------------- #
def h2_geometry(r_angstrom: float) -> list[tuple[str, tuple[float, float, float]]]:
    """H2 along z with bond length ``r_angstrom`` (Angstrom)."""
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(r_angstrom)))]


def hamiltonian_via_openfermion(r_angstrom: float) -> "cudaq.SpinOperator":
    """Build the JW Hamiltonian with PySCF + OpenFermion and convert to a SpinOperator.

    This is the fallback for CUDA-Q versions without ``cudaq.chemistry``.
    """
    from openfermion import MolecularData, QubitOperator, get_fermion_operator, jordan_wigner
    from openfermionpyscf import run_pyscf

    molecule = MolecularData(h2_geometry(r_angstrom), "sto-3g", multiplicity=1, charge=0)
    molecule = run_pyscf(molecule, run_scf=True, run_fci=False)
    qubit_op = jordan_wigner(get_fermion_operator(molecule.get_molecular_hamiltonian()))
    real_op = QubitOperator()
    for term, coeff in qubit_op.terms.items():  # Hermitian H => coefficients must be real
        if abs(complex(coeff).imag) > 1e-10:
            raise ValueError(f"non-real coefficient {coeff} on term {term}")
        real_op += QubitOperator(term, float(complex(coeff).real))
    return cudaq.SpinOperator(real_op)


def build_hamiltonian(r_angstrom: float) -> "cudaq.SpinOperator":
    """H2/STO-3G qubit Hamiltonian (Jordan-Wigner, 4 qubits) in Hartree.

    Uses CUDA-Q's built-in ``cudaq.chemistry.create_molecular_hamiltonian`` when this
    version provides it, otherwise falls back to :func:`hamiltonian_via_openfermion`.
    """
    chem = getattr(cudaq, "chemistry", None)
    if chem is not None and hasattr(chem, "create_molecular_hamiltonian"):
        hamiltonian, _ = chem.create_molecular_hamiltonian(h2_geometry(r_angstrom), "sto-3g", 1, 0)
        return hamiltonian
    return hamiltonian_via_openfermion(r_angstrom)


def count_pauli_terms(hamiltonian: "cudaq.SpinOperator") -> int:
    """Number of Pauli-string terms (the identity counts as one)."""
    return int(hamiltonian.term_count)


# --------------------------------------------------------------------------- #
# Ansatz and optimisation
# --------------------------------------------------------------------------- #
@cudaq.kernel
def uccsd_ansatz(theta: list[float]):
    """Hartree-Fock reference |1100> followed by the UCCSD operator (2 electrons, 4 qubits)."""
    q = cudaq.qvector(4)
    x(q[0])
    x(q[1])
    cudaq.kernels.uccsd(q, theta, 2, 4)


def num_parameters() -> int:
    """Number of UCCSD amplitudes for 2 electrons in 4 spin-orbitals (2 singles + 1 double = 3)."""
    return int(cudaq.kernels.uccsd_num_parameters(N_ELECTRONS, N_QUBITS))


def energy(hamiltonian: "cudaq.SpinOperator", theta: Sequence[float]) -> float:
    """<psi(theta)|H|psi(theta)> via ``cudaq.observe`` (Hartree)."""
    return float(cudaq.observe(uccsd_ansatz, hamiltonian, [float(t) for t in theta]).expectation())


@dataclass
class VqeResult:
    """Outcome of one VQE optimisation."""

    theta: np.ndarray
    energy: float
    n_evals: int
    history: list[float] = field(default_factory=list)  # energy at every cost-function evaluation


def run_vqe(
    hamiltonian: "cudaq.SpinOperator",
    theta0: Optional[np.ndarray] = None,
    method: str = "COBYLA",
    maxiter: int = 500,
) -> VqeResult:
    """Minimise the energy over the UCCSD parameters with a SciPy optimiser.

    ``theta0=None`` starts from zeros, i.e. exactly the Hartree-Fock state.
    """
    start = np.zeros(num_parameters()) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    history: list[float] = []

    def cost(theta: np.ndarray) -> float:
        value = energy(hamiltonian, theta)
        history.append(value)
        return value

    if method.upper() == "COBYLA":
        opt = minimize(cost, start, method="COBYLA", tol=1e-8, options={"rhobeg": 0.1, "maxiter": maxiter})
    elif method.upper() == "L-BFGS-B":
        opt = minimize(cost, start, method="L-BFGS-B", options={"maxiter": maxiter, "eps": 1e-4, "ftol": 1e-13})
    else:
        raise ValueError("method must be 'COBYLA' or 'L-BFGS-B'")
    return VqeResult(np.asarray(opt.x), float(opt.fun), len(history), history)


# --------------------------------------------------------------------------- #
# Classical references (PySCF)
# --------------------------------------------------------------------------- #
def pyscf_reference(r_angstrom: float) -> tuple[float, float]:
    """(E_HF, E_FCI) in Hartree for H2/STO-3G at bond length ``r_angstrom``."""
    from pyscf import fci, gto, scf

    mol = gto.M(atom=f"H 0 0 0; H 0 0 {r_angstrom}", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    e_fci = fci.FCI(mf).kernel()[0]
    return float(mf.e_tot), float(e_fci)


def hydrogen_atom_energy() -> float:
    """Ground-state energy (Hartree) of one H atom in STO-3G (UHF, doublet)."""
    from pyscf import gto, scf

    mol = gto.M(atom="H 0 0 0", spin=1, basis="sto-3g", verbose=0)
    return float(scf.UHF(mol).run().e_tot)


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PesRow:
    """One point on the potential energy surface."""

    R: float
    E_vqe: float
    E_fci: float
    E_hf: float

    @property
    def abs_error_mHa(self) -> float:
        """|E_vqe - E_fci| in milli-Hartree."""
        return abs(self.E_vqe - self.E_fci) * HARTREE_TO_MHA


def bond_lengths(start: float, stop: float, step: float) -> list[float]:
    """Inclusive grid with floating-point-safe rounding."""
    count = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 10) for i in range(count)]


def sweep(
    r_values: Sequence[float], method: str = "COBYLA", log: Callable[[str], None] = print
) -> tuple[list[PesRow], np.ndarray]:
    """VQE + FCI + HF at each bond length, warm-starting from the previous optimum.

    Returns the rows and the optimal parameters of the last point.
    """
    rows: list[PesRow] = []
    theta: Optional[np.ndarray] = None
    for r in r_values:
        e_hf, e_fci = pyscf_reference(r)
        result = run_vqe(build_hamiltonian(r), theta, method)
        theta = result.theta
        row = PesRow(r, result.energy, e_fci, e_hf)
        rows.append(row)
        log(f"  R={r:5.2f} A  E_vqe={row.E_vqe:.8f}  E_fci={row.E_fci:.8f}  "
            f"err={row.abs_error_mHa:.3e} mHa  ({result.n_evals} evals)")
    return rows, theta if theta is not None else np.zeros(num_parameters())


def refine_equilibrium(
    rows: Sequence[PesRow], theta_guess: Optional[np.ndarray] = None, method: str = "COBYLA"
) -> tuple[float, float]:
    """Locate the VQE energy minimum with a bounded 1-D search around the grid minimum.

    Each trial bond length runs a full VQE (so the result is a VQE-found minimum,
    not an interpolation). Returns (R_eq in A, E_min in Hartree).
    """
    best = min(rows, key=lambda r: r.E_vqe)
    lo, hi = best.R - 0.1, best.R + 0.1
    theta = theta_guess

    def objective(r: float) -> float:
        nonlocal theta
        res = run_vqe(build_hamiltonian(r), theta, method)
        theta = res.theta
        return res.energy

    opt = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    return float(opt.x), float(opt.fun)


# --------------------------------------------------------------------------- #
# Persistence and plots
# --------------------------------------------------------------------------- #
def save_pes_csv(rows: Sequence[PesRow], path: Path) -> None:
    """Write ``h2_pes.csv`` (R, E_vqe, E_fci, E_hf, abs_error_mHa)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CSV_FIELDS)
        for r in rows:
            w.writerow([f"{r.R:.2f}", f"{r.E_vqe:.12f}", f"{r.E_fci:.12f}", f"{r.E_hf:.12f}",
                        f"{r.abs_error_mHa:.6e}"])


def load_pes_csv(path: Path) -> list[dict[str, float]]:
    """Read ``h2_pes.csv`` back as a list of float dicts."""
    with path.open(newline="", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def plot_convergence(history: Sequence[float], e_fci: float, e_hf: float, out: Path) -> None:
    """Energy and error-vs-FCI against optimiser iteration at R = 0.735 A."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    it = np.arange(1, len(history) + 1)
    err = np.maximum(np.abs(np.asarray(history) - e_fci) * HARTREE_TO_MHA, ERROR_FLOOR_MHA)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
    a1.plot(it, history, color="#3b6ea5", lw=1.8, label="VQE (UCCSD)")
    a1.axhline(e_fci, color="k", ls="-", lw=1, label=f"FCI = {e_fci:.6f} Ha")
    a1.axhline(e_hf, color="tab:red", ls="--", lw=1, label=f"HF = {e_hf:.6f} Ha")
    a1.set(xlabel="Cost-function evaluation", ylabel="Energy (Ha)", title="VQE convergence, H$_2$ at R = 0.735 Å")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.semilogy(it, err, color="#3b6ea5", lw=1.8)
    a2.axhspan(ERROR_FLOOR_MHA, CHEMICAL_ACCURACY_MHA, color="#76b900", alpha=0.18, label="chemical accuracy (1.6 mHa)")
    a2.set(xlabel="Cost-function evaluation", ylabel="|E − E$_{FCI}$| (mHa)", title="Error vs exact FCI",
           ylim=(max(err.min() / 10, ERROR_FLOOR_MHA), err.max() * 3))
    a2.legend()
    a2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_pes(rows: Sequence[PesRow], e_h_atom: float, out: Path) -> None:
    """Potential energy curve: VQE points, FCI line, HF dashed, dissociation asymptote."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = [x.R for x in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.plot(r, [x.E_fci for x in rows], color="k", lw=1.8, label="FCI (exact)", zorder=2)
    ax.plot(r, [x.E_hf for x in rows], color="tab:red", ls="--", lw=1.5, label="Hartree-Fock", zorder=2)
    ax.plot(r, [x.E_vqe for x in rows], "o", color="#76b900", mec="k", mew=0.5, ms=5, label="VQE (UCCSD)", zorder=3)
    ax.axhline(2 * e_h_atom, color="grey", ls="--", lw=1, label="2 × E(H atom), STO-3G")
    ax.set(xlabel="H–H bond length R (Å)", ylabel="Energy (Ha)", title="H$_2$ potential energy curve (STO-3G)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_error(rows: Sequence[PesRow], out: Path) -> None:
    """|E_vqe - E_fci| in mHa against R with the chemical-accuracy band shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    err = np.maximum([x.abs_error_mHa for x in rows], ERROR_FLOOR_MHA)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.axhspan(ERROR_FLOOR_MHA, CHEMICAL_ACCURACY_MHA, color="#76b900", alpha=0.18)
    ax.text(rows[0].R, CHEMICAL_ACCURACY_MHA * 0.5, "chemical accuracy (1.6 mHa)", va="top", fontsize=9)
    ax.semilogy([x.R for x in rows], err, "o-", color="#3b6ea5", ms=4, lw=1.4)
    ax.set(xlabel="H–H bond length R (Å)", ylabel="|E$_{VQE}$ − E$_{FCI}$| (mHa)",
           title="VQE error against exact FCI", ylim=(max(err.min() / 10, ERROR_FLOOR_MHA), max(err.max() * 5, 5.0)))
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """CLI definition."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r-min", type=float, default=0.30)
    p.add_argument("--r-max", type=float, default=2.50)
    p.add_argument("--r-step", type=float, default=0.05)
    p.add_argument("--optimizer", choices=["COBYLA", "L-BFGS-B"], default="COBYLA")
    p.add_argument("--target", default="qpp-cpu", help="CUDA-Q target for observe (e.g. qpp-cpu or nvidia)")
    p.add_argument("--quick", action="store_true", help="coarse sweep (R=0.5..2.0 step 0.25)")
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/ (results/quick/ with --quick)")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or (common.RESULTS_DIR / ("quick" if args.quick else ""))
    t0 = time.perf_counter()
    try:
        cudaq.set_target(args.target)
    except RuntimeError as exc:
        print(f"Target '{args.target}' unavailable ({exc}); falling back to qpp-cpu.")
        cudaq.set_target("qpp-cpu")
    target = cudaq.get_target().name
    print(f"CUDA-Q {cudaq.__version__} | target={target} | optimizer={args.optimizer}")

    # 1. Hamiltonian check at the reference geometry.
    h_ref = build_hamiltonian(R_EQ_REFERENCE)
    n_terms = count_pauli_terms(h_ref)
    print(f"H2 Hamiltonian: {h_ref.qubit_count} qubits, {n_terms} Pauli terms (incl. identity), "
          f"{num_parameters()} UCCSD parameters")

    # 2. Convergence run at the reference geometry.
    e_hf_ref, e_fci_ref = pyscf_reference(R_EQ_REFERENCE)
    conv = run_vqe(h_ref, None, args.optimizer)
    conv_err = abs(conv.energy - e_fci_ref) * HARTREE_TO_MHA
    print(f"R=0.735 A: E_vqe={conv.energy:.8f} Ha, E_fci={e_fci_ref:.8f} Ha, error={conv_err:.3e} mHa "
          f"in {conv.n_evals} evaluations")
    plot_convergence(conv.history, e_fci_ref, e_hf_ref, out_dir / "vqe_convergence.png")

    # 3. Bond-length sweep with warm starts.
    if args.quick:
        r_values = bond_lengths(0.5, 2.0, 0.25)
    else:
        r_values = bond_lengths(args.r_min, args.r_max, args.r_step)
    print(f"Sweep over {len(r_values)} bond lengths:")
    rows, last_theta = sweep(r_values, args.optimizer)
    save_pes_csv(rows, out_dir / "h2_pes.csv")
    e_atom = hydrogen_atom_energy()
    plot_pes(rows, e_atom, out_dir / "h2_pes.png")
    plot_error(rows, out_dir / "h2_error.png")

    # 4. Equilibrium geometry found by VQE.
    best_grid = min(rows, key=lambda r: r.E_vqe)
    r_eq, e_min = refine_equilibrium(rows, None, args.optimizer)
    max_err = max(r.abs_error_mHa for r in rows)
    print(f"Grid minimum: R={best_grid.R:.2f} A, E={best_grid.E_vqe:.6f} Ha")
    print(f"Refined VQE equilibrium: R={r_eq:.4f} A, E_min={e_min:.6f} Ha")
    print(f"Max |E_vqe - E_fci| over sweep: {max_err:.3e} mHa "
          f"({'within' if max_err <= CHEMICAL_ACCURACY_MHA else 'EXCEEDS'} chemical accuracy)")

    summary = {
        "n_pauli_terms": n_terms, "n_qubits": int(h_ref.qubit_count), "n_parameters": num_parameters(),
        "optimizer": args.optimizer, "target": target, "n_points": len(rows),
        "convergence_R": R_EQ_REFERENCE, "convergence_error_mHa": conv_err, "convergence_evals": conv.n_evals,
        "grid_min_R": best_grid.R, "grid_min_E": best_grid.E_vqe,
        "refined_R_eq": r_eq, "refined_E_min": e_min,
        "max_abs_error_mHa": max_err, "mean_abs_error_mHa": float(np.mean([r.abs_error_mHa for r in rows])),
        "E_h_atom_sto3g": e_atom, "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "h2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    common.update_environment_file("vqe", {**common.environment_snapshot(), "target": target}, out_dir)
    print(f"Results in {out_dir} ({summary['runtime_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
