# gpu-quantum-sim

**GPU-accelerated quantum simulation and quantum chemistry with NVIDIA CUDA-Q.**

{{SUMMARY}}

{{HEADLINE_TABLE}}

> This README is generated from the files in `results/` by `make readme` (template: `docs/README.template.md`).
> Every number below comes from a run recorded in those files.

---

## 1. GHZ benchmark: CPU vs GPU statevector simulation

A GHZ circuit (`H` on qubit 0, then a chain of CNOTs, then `mz`) is the standard stress test for a statevector
simulator: it is cheap to write, trivial to verify (only `00…0` and `11…1` may appear, each ~50%), and touches the
whole state vector at every step. Each point is **1 warm-up + 5 timed runs** of `cudaq.sample` (1000 shots); the table
and plots show the median ± sample standard deviation. Targets: `qpp-cpu` (fp64) and `nvidia` (fp32, cuStateVec).
Points whose statevector does not fit in free RAM/VRAM (85% headroom) are skipped rather than crashing.

![GHZ runtime](results/ghz_benchmark.png)

{{GHZ_TABLE}}

{{SCALING}}

{{SPEEDUP_BLOCK}}

{{CPU_CAP_NOTE}}

### Why this is hard

A general n-qubit state is a vector of 2ⁿ complex amplitudes, so **memory doubles with every added qubit**, and every
gate must update (up to) **every amplitude**, so the work per gate doubles too. A GPU helps because those updates are
independent and memory-bandwidth-bound, which is exactly what thousands of GPU cores and high-bandwidth VRAM are good at.
The statevector alone needs:

{{MEMORY_TABLE}}

That wall is why 50-ish qubits is the practical ceiling for exact simulation on even the largest machines.

---

## 2. VQE on H₂ (STO-3G): potential energy curve validated against exact FCI

{{VQE_RESULTS}}

![VQE convergence](results/vqe_convergence.png)

![H2 potential energy curve](results/h2_pes.png)

![VQE error vs FCI](results/h2_error.png)

For R ≥ ~2.2 Å the energy landscape is very flat and COBYLA runs into its 500-evaluation cap
(visible in the evaluation counts printed by `make vqe`); the energies are still essentially exact.
The Hartree-Fock curve (dashed red) fails at stretched geometries because a single determinant cannot describe
a breaking bond; the UCCSD circuit recovers the missing correlation and goes to the correct dissociation limit
(2 × E(H atom), dashed grey).

### How VQE works

1. **Molecule → Hamiltonian.** PySCF computes the one- and two-electron integrals for H₂ in the STO-3G basis;
   CUDA-Q's `cudaq.chemistry.create_molecular_hamiltonian` (via OpenFermion-PySCF) assembles the second-quantised
   Hamiltonian and maps it with **Jordan-Wigner** onto 4 qubits (one per spin-orbital), giving a sum of 15 Pauli strings.
2. **Hamiltonian → circuit.** Start from the Hartree-Fock reference state `|1100⟩` and apply the **UCCSD** operator
   `exp(T − T†)` (`cudaq.kernels.uccsd`), whose 3 parameters are the singles and doubles excitation amplitudes.
3. **Classical optimiser loop.** `cudaq.observe` evaluates ⟨ψ(θ)|H|ψ(θ)⟩; SciPy's COBYLA proposes new θ until the energy
   stops decreasing. By the variational principle the result is an upper bound on the ground-state energy.
4. **Sweep.** Repeat for each bond length, warm-starting from the previous optimum, and compare with PySCF FCI.

---

## Hardware and software used

{{HARDWARE}}

## Reproduce

```bash
git clone https://github.com/KOBA-Devrshi/gpu-quantum-sim
cd gpu-quantum-sim
make install        # pip install -r requirements.txt
make test           # pytest
make quick          # reduced run on CPU in < 2 minutes (writes results/quick/)
make run            # full experiments: GHZ benchmark + H2 VQE sweep, regenerates every plot
make readme         # rebuild this README from results/
```

Useful flags: `python -m src.ghz_benchmark --max-qubits 28 --max-cpu-qubits 24`, `--cpu-only`, `--gpu-precision fp64`,
`--force` (re-measure rows already in the CSV); `python -m src.h2_vqe --optimizer L-BFGS-B`. The GHZ sweep is
resumable: points already in `results/ghz_benchmark.csv` are reused.

**Free GPU run:** open `notebooks/colab_quickstart.ipynb` in Google Colab (Runtime → T4 GPU), run all cells,
download `results/`, drop it into this repo and run `make readme`.

If no NVIDIA GPU is detected the GPU benchmark is skipped with a clear message and everything else still runs.

## Limitations

- **This is classical simulation.** It runs on ordinary CPUs/GPUs and says nothing about quantum advantage or noise;
  there is no noise model and expectation values are exact, not shot-sampled.
- **H₂ is small enough to solve exactly.** With 4 qubits and 3 parameters, exact FCI is instant and UCCSD spans the
  full singlet space of the minimal basis, so errors of 10⁻⁷ mHa or smaller mostly reflect optimiser tolerance and floating-point
  round-off. The experiment validates the pipeline (Hamiltonian → ansatz → optimiser); it does not show VQE beating classical chemistry.
- **Benchmarks depend on the hardware** (CPU model, core count, GPU model, driver, CUDA version) and on CUDA-Q's version.
- **The CPU baseline is `qpp-cpu`**, CUDA-Q's reference CPU simulator, in fp64 and without multi-core tuning here, versus the GPU
  target in **fp32**. Speedups over it overstate the gain relative to a heavily optimised CPU simulator and mix precision
  with hardware; `--gpu-precision fp64` gives a like-for-like precision comparison.
- GHZ circuits are structured (CNOT chain, a single GHZ superposition); other circuits, with different gate mixes, can scale differently.

## Résumé bullet

> {{RESUME_BULLET}}

## Repository layout

```
src/common.py          hardware detection, memory estimator, run metadata
src/ghz_benchmark.py   Part 1: GHZ kernel, CPU/GPU benchmark, plots
src/h2_vqe.py          Part 2: H2 Hamiltonian, UCCSD VQE, FCI/HF references, sweep, plots
src/build_readme.py    fills this README from results/
tests/                 pytest: GHZ correctness, 15 Pauli terms, VQE vs FCI, memory estimator, README helpers
notebooks/             Colab quickstart (thin wrapper around the CLI scripts)
results/               CSVs, plots, summaries and environment.json written by the scripts
```

MIT licensed.
