"""Tests de la Actividad 1: difusión estacionaria con conductividad variable.

Cubren lo que pide el enunciado (ensamblaje, condición de contorno y caso de
referencia) y además: validaciones de entrada, comparación de solvers, balance
de energía, orden de convergencia y un caso de verificación con otros u0 y
u_inf para detectar parámetros fijados dentro del código.
"""
import numpy as np
import pytest

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.linear_solvers import TridiagonalSystem, solve_tridiagonal
from minipde.models.activity1_cases import FGMPlate, physical_case, verification_case
from minipde.models.diffusion_stationary import (
    StationaryDiffusionProblem,
    assemble,
    energy_balance,
    solve,
)
from minipde.operators import interface_conductivity
from minipde.verification import l2_error, max_error, observed_order

# --- Ensamblaje -------------------------------------------------------------

# Matriz y vector calculados a mano en la Fase 2 (N = 5, media armónica,
# caso de verificación, Robin con media celda).
A_HAND_N5 = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [-5271.03, 9216.71, -3945.68, 0.0, 0.0],
    [0.0, -3945.68, 6542.04, -2596.36, 0.0],
    [0.0, 0.0, -2596.36, 3754.98, -1158.62],
    [0.0, 0.0, 0.0, -1158.62, 2158.62],
])
B_HAND_N5 = np.array([400.0, 12_500.0, 25_000.0, 37_500.0, 1_325_000.0])


def test_assembly_matches_hand_computed_matrix_n5():
    problem, _, _ = verification_case()
    *_, system = assemble(problem, 5)
    np.testing.assert_allclose(system.to_dense(), A_HAND_N5, rtol=0, atol=0.01)
    np.testing.assert_allclose(system.rhs, B_HAND_N5, rtol=1e-12)


def test_assembly_structure_symmetry_and_row_sums():
    """Comprobaciones de la Fase 2: simetría salvo la fila 0, filas
    interiores que suman 0 y fila de Robin que suma h."""
    problem, _, _ = verification_case()
    *_, system = assemble(problem, 21)
    A = system.to_dense()
    np.testing.assert_allclose(A[1:, 1:], A[1:, 1:].T, rtol=1e-14)
    np.testing.assert_allclose(A[1:-1].sum(axis=1), 0.0, atol=1e-9)
    assert A[-1].sum() == pytest.approx(problem.right.h, rel=1e-12)


def test_interface_conductivity_means():
    k = np.array([2.0, 8.0])
    assert interface_conductivity(k, "harmonic")[0] == pytest.approx(3.2)
    assert interface_conductivity(k, "arithmetic")[0] == pytest.approx(5.0)
    # La armónica nunca supera a la aritmética (resistencias en serie)
    ks = np.linspace(1.0, 15.0, 30)
    assert np.all(interface_conductivity(ks, "harmonic")
                  <= interface_conductivity(ks, "arithmetic") + 1e-14)


# --- Condiciones de contorno ------------------------------------------------

def test_dirichlet_value_is_imposed_exactly():
    problem, _, _ = verification_case()
    sol = solve(problem, 21)
    assert sol.u[0] == problem.left.value


def test_robin_half_cell_is_exact_for_linear_solution():
    """Con k constante y q = 0 la solución exacta es lineal y el esquema
    (interior + Robin de media celda) la reproduce sin error."""
    k, L, u0, h, u_inf = 4.0, 0.02, 300.0, 50.0, 900.0
    slope = h * (u_inf - u0) / (k + h * L)
    problem = StationaryDiffusionProblem(
        L, lambda x: np.full_like(x, k), lambda x: np.zeros_like(x),
        DirichletBC(u0), RobinBC(h, u_inf))
    sol = solve(problem, 11)
    np.testing.assert_allclose(sol.u, u0 + slope * sol.x, rtol=0, atol=1e-9)
    # La condición Robin se cumple en el último nodo
    assert -k * slope == pytest.approx(h * (sol.u[-1] - u_inf), rel=1e-10)


# --- Caso de referencia y convergencia --------------------------------------

def test_reference_case_error_and_second_order():
    problem, exact, _ = verification_case()
    sizes, errors = [], []
    for n in (21, 41, 81, 161):
        sol = solve(problem, n)
        sizes.append(sol.dx)
        errors.append(max_error(sol.u, exact(sol.x)))
    assert errors[-1] < 0.02                              # K
    assert np.all(np.abs(observed_order(sizes, errors) - 2.0) < 0.05)


@pytest.mark.parametrize("u0, u_inf", [(300.0, 900.0), (500.0, 2000.0), (400.0, 400.0)])
def test_reference_case_with_other_boundary_data(u0, u_inf):
    """Otros u0 y u_inf (B se recalcula con su fórmula): si algún valor
    estuviera fijado dentro del código, el error no bajaría con orden 2."""
    problem, exact, _ = verification_case(FGMPlate(u0=u0, u_inf=u_inf))
    e41 = max_error(solve(problem, 41).u, exact(solve(problem, 41).x))
    e81 = max_error(solve(problem, 81).u, exact(solve(problem, 81).x))
    assert e81 < 0.2
    assert np.log2(e41 / e81) == pytest.approx(2.0, abs=0.1)


def test_l2_error_of_constant_error_is_that_constant():
    x = np.linspace(0.0, 1.0, 11)
    assert l2_error(x, np.full(11, 3.0), np.zeros(11)) == pytest.approx(3.0)


# --- Resolución lineal, residuo y balance -----------------------------------

@pytest.mark.parametrize("method", ["scipy", "numpy"])
def test_thomas_agrees_with_library_solvers(method):
    problem, _, _ = verification_case()
    u_thomas = solve(problem, 161, method="thomas").u
    u_other = solve(problem, 161, method=method).u
    np.testing.assert_allclose(u_thomas, u_other, rtol=1e-10)


def test_tridiagonal_matvec_matches_dense_product():
    rng = np.random.default_rng(0)
    system = TridiagonalSystem(rng.random(5), rng.random(6) + 2.0, rng.random(5), rng.random(6))
    u = rng.random(6)
    np.testing.assert_allclose(system.matvec(u), system.to_dense() @ u, rtol=1e-14)
    np.testing.assert_allclose(system.residual(solve_tridiagonal(system)), 0.0, atol=1e-12)


@pytest.mark.parametrize("case", ["verification", "physical"])
def test_residual_and_energy_balance_close(case):
    problem = verification_case()[0] if case == "verification" else physical_case()
    sol = solve(problem, 81)
    assert sol.residual_norm() < 1e-12
    assert abs(energy_balance(sol).defect) < 1e-11


# --- Variantes de la condición Robin (diagnóstico) --------------------------

@pytest.mark.parametrize("scheme, low, high", [
    ("half_cell", 1.95, 2.05),
    ("backward", 0.8, 1.1),
    ("one_sided", 1.5, 2.0),
])
def test_robin_variants_observed_order(scheme, low, high):
    problem, exact, _ = verification_case(robin_scheme=scheme)
    errors = [max_error(s.u, exact(s.x)) for s in (solve(problem, n) for n in (41, 81))]
    assert low < np.log2(errors[0] / errors[1]) < high


def test_only_half_cell_conserves_energy():
    for scheme in ("backward", "one_sided"):
        problem, _, _ = verification_case(robin_scheme=scheme)
        assert abs(energy_balance(solve(problem, 41)).defect) > 1e-4


# --- Validaciones -----------------------------------------------------------

def _problem(k=lambda x: 1.0 + x, q=lambda x: np.zeros_like(x)):
    return StationaryDiffusionProblem(1.0, k, q, DirichletBC(0.0), RobinBC(1.0, 1.0))


def test_rejects_non_positive_conductivity():
    with pytest.raises(ValueError):
        solve(_problem(k=lambda x: 1.0 - 2.0 * x), 11)
    with pytest.raises(ValueError):
        interface_conductivity([1.0, 0.0, 2.0])


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        RobinBC(-1.0, 300.0)                       # h < 0
    with pytest.raises(ValueError):
        RobinBC(10.0, 300.0, scheme="centrada")    # esquema desconocido
    with pytest.raises(ValueError):
        DirichletBC(float("nan"))
    with pytest.raises(ValueError):
        StationaryDiffusionProblem(0.0, np.ones_like, np.zeros_like,
                                   DirichletBC(0.0), RobinBC(1.0, 1.0))
    with pytest.raises(ValueError):
        solve(_problem(), 2)                        # muy pocos nodos
    with pytest.raises(ValueError):
        solve(_problem(), 11, mean="geometric")
    with pytest.raises(ValueError):
        solve(_problem(q=lambda x: np.full_like(x, np.inf)), 11)
    with pytest.raises(ValueError):
        solve(_problem(), 11, method="lu")
