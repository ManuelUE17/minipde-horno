"""Difusión estacionaria 1D con conductividad variable (Actividad 1).

Problema:
    -d/dx [ k(x) du/dx ] = q(x),     0 < x < L
    u(0) = u0                        (Dirichlet)
    -k(L) u'(L) = h [u(L) - u_inf]   (Robin)

Discretización conservativa por balance de flujos en una malla uniforme de
N nodos (ver actividad1/fase2-discretizacion.md en el proyecto). Este módulo
solo define el problema y orquesta las piezas: la malla (minipde.mesh), el
ensamblaje (minipde.operators), las condiciones de contorno
(minipde.boundary_conditions) y la resolución (minipde.linear_solvers).
Ningún parámetro físico está fijado aquí: todos llegan en el problema.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from minipde.boundary_conditions import (
    DirichletBC,
    RobinBC,
    apply_dirichlet_left,
    apply_robin_right,
)
from minipde.linear_solvers import TridiagonalSystem, solve_tridiagonal
from minipde.mesh import uniform_grid
from minipde.operators import diffusion_system, interface_conductivity


@dataclass(frozen=True)
class StationaryDiffusionProblem:
    """Datos del problema: longitud [m], k(x) [W/(m K)], q(x) [W/m^3] y contornos."""
    length: float
    conductivity: Callable[[np.ndarray], np.ndarray]
    source: Callable[[np.ndarray], np.ndarray]
    left: DirichletBC
    right: RobinBC

    def __post_init__(self):
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("length must be finite and positive")
        if not callable(self.conductivity) or not callable(self.source):
            raise TypeError("conductivity and source must be callables of x")
        if not isinstance(self.left, DirichletBC) or not isinstance(self.right, RobinBC):
            raise TypeError("left must be a DirichletBC and right a RobinBC")

    def evaluate(self, x):
        """Evalúa k(x) y q(x) en los nodos y comprueba que son admisibles."""
        x = np.asarray(x, dtype=float)
        k = np.broadcast_to(np.asarray(self.conductivity(x), dtype=float), x.shape).copy()
        q = np.broadcast_to(np.asarray(self.source(x), dtype=float), x.shape).copy()
        if not np.all(np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("k(x) must be finite and strictly positive at every node")
        if not np.all(np.isfinite(q)):
            raise ValueError("q(x) must be finite at every node")
        return k, q


@dataclass
class DiffusionSolution:
    """Resultado de una resolución, con todo lo necesario para verificarla."""
    x: np.ndarray
    u: np.ndarray
    k_nodes: np.ndarray
    k_faces: np.ndarray
    q_nodes: np.ndarray
    dx: float
    system: TridiagonalSystem
    problem: StationaryDiffusionProblem
    mean: str
    method: str

    def residual_norm(self, relative: bool = True) -> float:
        """||A u - b||_2, relativo a ||b||_2 por defecto."""
        r = np.linalg.norm(self.system.residual(self.u))
        if not relative:
            return float(r)
        nb = np.linalg.norm(self.system.rhs)
        return float(r / nb) if nb > 0 else float(r)


@dataclass(frozen=True)
class EnergyBalance:
    """Balance global discreto, en W/m^2 (ver fase 2, sección 8)."""
    q_coolant: float    # calor que sale al refrigerante por x = 0
    q_gas: float        # calor que entra desde el gas por x = L
    q_absorbed: float   # calor generado en la placa (regla del trapecio)
    defect: float       # (q_coolant - q_gas - q_absorbed) / escala


def assemble(problem: StationaryDiffusionProblem, n_nodes: int, mean: str = "harmonic"):
    """Malla + ensamblaje + contornos. Devuelve (x, k_nodes, k_faces, q_nodes, dx, system)."""
    x = uniform_grid(0.0, problem.length, n_nodes)
    if x.size < 3:
        raise ValueError("at least 3 nodes are required")
    k_nodes, q_nodes = problem.evaluate(x)
    k_faces = interface_conductivity(k_nodes, mean)
    system, dx = diffusion_system(x, k_faces, q_nodes)
    apply_dirichlet_left(system, problem.left)
    apply_robin_right(system, problem.right, dx, k_faces[-1], k_nodes[-1], q_nodes[-1])
    return x, k_nodes, k_faces, q_nodes, dx, system


def solve(problem: StationaryDiffusionProblem, n_nodes: int, mean: str = "harmonic",
          method: str = "thomas") -> DiffusionSolution:
    """Ensambla y resuelve. method: "thomas" (MiniPDE), "scipy" o "numpy"."""
    x, k_nodes, k_faces, q_nodes, dx, system = assemble(problem, n_nodes, mean)
    u = solve_tridiagonal(system, method)
    return DiffusionSolution(x, u, k_nodes, k_faces, q_nodes, dx, system, problem, mean, method)


def energy_balance(sol: DiffusionSolution) -> EnergyBalance:
    """Q_refrigerante = Q_gas + Q_absorbido, con magnitudes discretas.

    Q_refr = G_{1/2} (u_1 - u_0) + q_0 dx/2     (media celda del nodo 0)
    Q_gas  = h (u_inf - u_M)
    Q_abs  = dx [q_0/2 + sum_{i=1}^{M-1} q_i + q_M/2]   (trapecio)

    Con la condición Robin de media celda el esquema es conservativo y el
    defecto es del orden del redondeo.
    """
    u, q, dx = sol.u, sol.q_nodes, sol.dx
    g_half = sol.k_faces[0] / dx
    q_coolant = g_half * (u[1] - u[0]) + q[0] * dx / 2.0
    q_gas = sol.problem.right.h * (sol.problem.right.u_inf - u[-1])
    q_absorbed = dx * (q.sum() - 0.5 * (q[0] + q[-1]))
    scale = max(abs(q_coolant), abs(q_gas) + abs(q_absorbed))
    defect = (q_coolant - q_gas - q_absorbed) / scale if scale > 0 else 0.0
    return EnergyBalance(float(q_coolant), float(q_gas), float(q_absorbed), float(defect))
