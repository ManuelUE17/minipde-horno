"""Condiciones de contorno para la difusión estacionaria 1D (Actividad 1).

- Dirichlet en x = 0:  u(0) = u0.
- Robin en x = L:      -k(L) u'(L) = h [u(L) - u_inf].

Cada condición rellena su fila de un TridiagonalSystem ya ensamblado en los
nodos interiores (ver minipde.operators.diffusion_system). Las filas están en
forma de balance de energía, en W/m^2.
"""
from dataclasses import dataclass

import numpy as np

from minipde.linear_solvers import TridiagonalSystem

ROBIN_SCHEMES = ("half_cell", "backward", "one_sided")


@dataclass(frozen=True)
class DirichletBC:
    """Temperatura impuesta: u = value."""
    value: float

    def __post_init__(self):
        if not np.isfinite(self.value):
            raise ValueError("Dirichlet value must be finite")


@dataclass(frozen=True)
class RobinBC:
    """Convección: -k(L) u'(L) = h [u(L) - u_inf].

    scheme:
      "half_cell" (por defecto): balance en la media celda [L - dx/2, L].
                                 Conservativo y de orden 2.
      "backward":  derivada hacia atrás de 2 puntos. Orden 1 (solo para comparar).
      "one_sided": derivada hacia atrás de 3 puntos. Orden 2 formal, pero no
                   conservativa (solo para comparar).
    """
    h: float
    u_inf: float
    scheme: str = "half_cell"

    def __post_init__(self):
        if not np.isfinite(self.h) or self.h < 0:
            raise ValueError("the convection coefficient h must be finite and >= 0")
        if not np.isfinite(self.u_inf):
            raise ValueError("u_inf must be finite")
        if self.scheme not in ROBIN_SCHEMES:
            raise ValueError(f"unknown Robin scheme {self.scheme!r}; use one of {ROBIN_SCHEMES}")


def apply_dirichlet_left(system: TridiagonalSystem, bc: DirichletBC) -> None:
    """Fila 0:  u_0 = u0  (A[0,0] = 1, A[0,1] = 0, b[0] = u0)."""
    system.diag[0] = 1.0
    system.upper[0] = 0.0
    system.rhs[0] = bc.value


def apply_robin_right(system: TridiagonalSystem, bc: RobinBC, dx: float,
                      k_face: float, k_wall: float, q_wall: float) -> None:
    """Fila M (último nodo, x = L) según bc.scheme.

    k_face: conductividad en la última cara, x_{M-1/2}.
    k_wall: conductividad en el nodo M (x = L).
    q_wall: fuente en el nodo M.

    half_cell:  G (u_M - u_{M-1}) + h (u_M - u_inf) = q_M dx / 2,   G = k_face / dx
    backward:   (k_wall/dx) (u_M - u_{M-1}) + h (u_M - u_inf) = 0
    one_sided:  (k_wall/(2 dx)) (3 u_M - 4 u_{M-1} + u_{M-2}) + h (u_M - u_inf) = 0
                El término en u_{M-2} se elimina con la fila M-1 para que el
                sistema siga siendo tridiagonal (misma solución).
    """
    if dx <= 0 or k_face <= 0 or k_wall <= 0:
        raise ValueError("dx, k_face and k_wall must be strictly positive")
    m = system.size - 1
    h, u_inf = bc.h, bc.u_inf

    if bc.scheme == "half_cell":
        g = k_face / dx
        system.lower[m - 1] = -g
        system.diag[m] = g + h
        system.rhs[m] = q_wall * dx / 2.0 + h * u_inf
    elif bc.scheme == "backward":
        g = k_wall / dx
        system.lower[m - 1] = -g
        system.diag[m] = g + h
        system.rhs[m] = h * u_inf
    else:  # one_sided
        if m < 2:
            raise ValueError("the one-sided scheme needs at least 3 nodes")
        g = k_wall / (2.0 * dx)
        a_m2, a_m1, a_m, r = g, -4.0 * g, 3.0 * g + h, h * u_inf
        # Eliminación de u_{M-2} restando f * (fila M-1); A[M-1, M-2] = lower[M-2]
        f = a_m2 / system.lower[m - 2]
        a_m1 -= f * system.diag[m - 1]
        a_m -= f * system.upper[m - 1]
        r -= f * system.rhs[m - 1]
        system.lower[m - 1] = a_m1
        system.diag[m] = a_m
        system.rhs[m] = r
