# gpu-quantum-sim

**GPU-accelerated quantum simulation and quantum chemistry with NVIDIA CUDA-Q.**

Two experiments built on NVIDIA CUDA-Q: (1) a CPU-vs-GPU statevector benchmark on GHZ circuits and (2) a variational quantum eigensolver (VQE) with a UCCSD ansatz that reproduces the H₂ potential energy curve and is validated against exact FCI. The GPU target simulated up to **30 qubits**, about **10,570× faster than CUDA-Q's reference CPU simulator (qpp-cpu, fp64) at n = 22**. Across **45 bond lengths** (0.30–2.50 Å) the VQE energy stays within **1.4 × 10⁻⁷ mHa** of FCI, far inside the 1.6 mHa chemical-accuracy threshold.

| Metric | Value |
|---|---|
| Max qubits simulated (CPU, qpp-cpu fp64) | 22 |
| Max qubits simulated (GPU, nvidia fp32) | 30 |
| GPU speedup at largest common n | 10,570× at n = 22 |
| Pauli terms in H₂ Hamiltonian | 15 (incl. identity), 4 qubits |
| VQE equilibrium (refined) | R = 0.7349 Å, E = -1.137306 Ha |
| Max VQE error vs FCI over sweep | 1.4 × 10⁻⁷ mHa |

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

| n | statevector size (fp32 / fp64) | CPU median ± std | GPU median ± std | speedup |
|---|---|---|---|---|
| 20 | 8 MiB / 16 MiB | 9.81 ± 0.59 s | 1.96 ± 0.10 ms | 5,011× |
| 21 | 16 MiB / 32 MiB | 21.26 ± 0.70 s | 2.70 ± 0.02 ms | 7,863× |
| 22 | 32 MiB / 64 MiB | 45.18 ± 0.63 s | 4.27 ± 0.02 ms | 10,570× |
| 23 | 64 MiB / 128 MiB | – | 7.87 ± 0.15 ms | – |
| 24 | 128 MiB / 256 MiB | – | 14.03 ± 0.18 ms | – |
| 25 | 256 MiB / 512 MiB | – | 26.43 ± 1.33 ms | – |
| 26 | 512 MiB / 1.0 GiB | – | 49.20 ± 0.09 ms | – |
| 27 | 1.0 GiB / 2.0 GiB | – | 102.60 ± 0.14 ms | – |
| 28 | 2.0 GiB / 4.0 GiB | – | 204.18 ± 0.26 ms | – |
| 29 | 4.0 GiB / 8.0 GiB | – | 421.41 ± 0.24 ms | – |
| 30 | 8.0 GiB / 16.0 GiB | – | 881.17 ± 0.26 ms | – |

In the measured CPU data, runtime grew by a factor of **2.15 per added qubit** (n = 20 → 22), consistent with O(n · 2ⁿ) total work for an n-gate circuit.

![GPU speedup](results/ghz_speedup.png)

The CPU sweep stops at n = 22 although memory on the build host would hold up to n = 29 (fp64): `qpp-cpu` needed about 45.2 s per run at n = 22 on a 2-thread machine, so larger points did not fit in the session's time budget. On a multi-core workstation raise `--max-cpu-qubits`.

### Why this is hard

A general n-qubit state is a vector of 2ⁿ complex amplitudes, so **memory doubles with every added qubit**, and every
gate must update (up to) **every amplitude**, so the work per gate doubles too. A GPU helps because those updates are
independent and memory-bandwidth-bound, which is exactly what thousands of GPU cores and high-bandwidth VRAM are good at.
The statevector alone needs:

| Qubits | fp32 (complex64) | fp64 (complex128) |
|---|---|---|
| 20 | 8 MiB | 16 MiB |
| 30 | 8 GiB | 16 GiB |
| 40 | 8 TiB | 16 TiB |
| 50 | 8 PiB | 16 PiB |

That wall is why 50-ish qubits is the practical ceiling for exact simulation on even the largest machines.

---

## 2. VQE on H₂ (STO-3G): potential energy curve validated against exact FCI

- Hamiltonian: 4 qubits, **15 Pauli terms** (including the identity); UCCSD has 3 parameters.
- At R = 0.735 Å: |E_VQE − E_FCI| = 4.9 × 10⁻¹² mHa after 90 cost-function evaluations (COBYLA).
- Equilibrium found by VQE: grid minimum R = 0.75 Å (E = -1.137117 Ha); refined with a bounded 1-D search (a full VQE at every trial R): **R = 0.7349 Å, E = -1.137306 Ha**.
- Max error over all 45 points: **1.4 × 10⁻⁷ mHa**; mean 5.9 × 10⁻⁹ mHa.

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

- **CPU benchmark** (qpp-cpu, fp64): Intel(R) Xeon(R) CPU @ 2.00GHz, 2 hardware thread(s), 11.19 GiB RAM available, GPU Tesla T4 (15 GiB VRAM, driver 580.82.07)
- **GPU benchmark** (nvidia, fp32): Intel(R) Xeon(R) CPU @ 2.00GHz, 2 hardware thread(s), 11.19 GiB RAM available, GPU Tesla T4 (15 GiB VRAM, driver 580.82.07)
- **VQE** (target qpp-cpu): Intel(R) Xeon(R) CPU @ 2.00GHz, 2 hardware thread(s), 10.91 GiB RAM available, GPU Tesla T4 (15 GiB VRAM, driver 580.82.07)
- **Software**: Python 3.13.18, CUDA-Q 0.17.0 (cuda-quantum-cu13 0.17.0), PySCF 2.15.1, OpenFermion 1.8.1, SciPy 1.16.3, NumPy 2.4.6.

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

> GPU-accelerated statevector simulation up to 30 qubits with NVIDIA CUDA-Q/cuStateVec (~10,570× faster than CUDA-Q's reference CPU simulator, qpp-cpu, at n = 22); VQE with a UCCSD ansatz reproduces the H₂ potential energy curve (STO-3G, 0.30–2.50 Å) within 1.4 × 10⁻⁷ mHa of exact FCI (chemical accuracy = 1.6 mHa).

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
