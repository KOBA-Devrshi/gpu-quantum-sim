"""H2 Hamiltonian and VQE validation against PySCF FCI."""
import numpy as np
import pytest

from src import h2_vqe as hv


@pytest.fixture(scope="module")
def h_eq():
    return hv.build_hamiltonian(hv.R_EQ_REFERENCE)


def test_pauli_term_count_is_15(h_eq):
    assert hv.count_pauli_terms(h_eq) == 15
    assert h_eq.qubit_count == 4


def test_uccsd_has_three_parameters():
    assert hv.num_parameters() == 3


def test_hartree_fock_energy_matches_pyscf(h_eq):
    e_hf, _ = hv.pyscf_reference(hv.R_EQ_REFERENCE)
    # theta = 0 leaves the circuit in the Hartree-Fock determinant.
    assert hv.energy(h_eq, np.zeros(3)) == pytest.approx(e_hf, abs=1e-8)


def test_vqe_within_chemical_accuracy_at_equilibrium(h_eq):
    _, e_fci = hv.pyscf_reference(hv.R_EQ_REFERENCE)
    result = hv.run_vqe(h_eq)
    err_mha = abs(result.energy - e_fci) * hv.HARTREE_TO_MHA
    assert err_mha < hv.CHEMICAL_ACCURACY_MHA
    assert result.energy == pytest.approx(-1.1373, abs=1e-4)
    assert len(result.history) == result.n_evals


def test_vqe_energy_never_below_fci(h_eq):
    # Variational principle: no parameter set may beat the exact ground state.
    _, e_fci = hv.pyscf_reference(hv.R_EQ_REFERENCE)
    rng = np.random.default_rng(0)
    for theta in rng.uniform(-1.0, 1.0, size=(5, 3)):
        assert hv.energy(h_eq, theta) >= e_fci - 1e-9


def test_lbfgsb_optimizer_also_converges(h_eq):
    _, e_fci = hv.pyscf_reference(hv.R_EQ_REFERENCE)
    result = hv.run_vqe(h_eq, method="L-BFGS-B")
    assert abs(result.energy - e_fci) * hv.HARTREE_TO_MHA < hv.CHEMICAL_ACCURACY_MHA


def test_openfermion_fallback_matches_builtin_helper(h_eq):
    fallback = hv.hamiltonian_via_openfermion(hv.R_EQ_REFERENCE)
    assert hv.count_pauli_terms(fallback) == 15
    e_builtin = np.linalg.eigvalsh(np.array(h_eq.to_matrix()))[0]
    e_fallback = np.linalg.eigvalsh(np.array(fallback.to_matrix()))[0]
    assert e_fallback == pytest.approx(e_builtin, abs=1e-9)


def test_bond_length_grid_matches_spec():
    grid = hv.bond_lengths(0.30, 2.50, 0.05)
    assert len(grid) == 45 and grid[0] == 0.30 and grid[-1] == 2.50


def test_dissociation_limit_is_two_hydrogen_atoms():
    e_atom = hv.hydrogen_atom_energy()
    _, e_fci_far = hv.pyscf_reference(6.0)
    assert e_fci_far == pytest.approx(2 * e_atom, abs=1e-4)
