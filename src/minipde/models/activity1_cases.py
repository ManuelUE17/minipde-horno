"""Casos de la Actividad 1: placa FGM acero -> ZrO2 (ver fase 1 en el proyecto).

- verification_case: absorción lineal; tiene solución exacta (manufacturada)
      u_m(x) = u0 + A x + C x^2 + B ln(k(x)/k_m)
- physical_case: absorción de Beer-Lambert q_s exp(-alpha (L - x)); sin
      solución cerrada sencilla.

Los dos casos comparten placa (L, k(x)) y contornos (u0, h, u_inf): la matriz A
es la misma y solo cambia la fuente q(x).
"""
from dataclasses import dataclass

import numpy as np

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.models.diffusion_stationary import StationaryDiffusionProblem


@dataclass(frozen=True)
class FGMPlate:
    """Placa con gradiente funcional, k lineal (regla de las mezclas)."""
    length: float = 0.01        # m
    k_metal: float = 15.0       # W/(m K), x = 0
    k_ceramic: float = 2.0      # W/(m K), x = L
    u0: float = 400.0           # K, cara refrigerada
    h: float = 1000.0           # W/(m^2 K)
    u_inf: float = 1300.0       # K, gas

    def __post_init__(self):
        if self.length <= 0 or self.k_metal <= 0 or self.k_ceramic <= 0 or self.h < 0:
            raise ValueError("invalid plate parameters")

    @property
    def beta(self) -> float:
        """Pendiente de k(x), k' = (k_c - k_m) / L  [W/(m^2 K)]."""
        return (self.k_ceramic - self.k_metal) / self.length

    def conductivity(self, x):
        return self.k_metal + self.beta * np.asarray(x, dtype=float)


def verification_case(plate: FGMPlate = FGMPlate(), q_wall: float = 2e7,
                      robin_scheme: str = "half_cell"):
    """Absorción lineal q(0) = 0, q(L) = q_wall. Devuelve (problem, exact, coeffs).

    A y C se fijan con q(0) = 0 y q(L) = q_wall; B con la condición Robin
    (fórmulas de la fase 1, sección 3.3).
    """
    if plate.h <= 0:
        raise ValueError("the verification case needs h > 0")
    L, km, kc, b = plate.length, plate.k_metal, plate.k_ceramic, plate.beta
    h, u0, u_inf = plate.h, plate.u0, plate.u_inf
    C = q_wall / (-4.0 * b * L)
    A = 2.0 * C * km / (-b)
    B = (u_inf - u0 - A * L - C * L**2 - (kc / h) * (A + 2.0 * C * L)) / (np.log(kc / km) + b / h)

    def exact(x):
        x = np.asarray(x, dtype=float)
        return u0 + A * x + C * x**2 + B * np.log(plate.conductivity(x) / km)

    def source(x):
        # q = -(k u_m')' = -A beta - 2 C k_m - 4 C beta x
        return -A * b - 2.0 * C * km - 4.0 * C * b * np.asarray(x, dtype=float)

    problem = StationaryDiffusionProblem(
        L, plate.conductivity, source, DirichletBC(u0), RobinBC(h, u_inf, robin_scheme))
    return problem, exact, {"A": A, "B": B, "C": C}


def physical_case(plate: FGMPlate = FGMPlate(), q_surface: float = 3e7,
                  absorption: float = 300.0, robin_scheme: str = "half_cell"):
    """Absorción de Beer-Lambert: q(x) = q_s exp(-alpha (L - x))."""
    if q_surface < 0 or absorption <= 0:
        raise ValueError("q_surface must be >= 0 and absorption > 0")
    L = plate.length

    def source(x):
        return q_surface * np.exp(-absorption * (L - np.asarray(x, dtype=float)))

    return StationaryDiffusionProblem(
        L, plate.conductivity, source, DirichletBC(plate.u0),
        RobinBC(plate.h, plate.u_inf, robin_scheme))


def absorbed_heat_exact(q_surface: float, absorption: float, length: float) -> float:
    """Integral exacta de la fuente de Beer-Lambert, en W/m^2."""
    return q_surface / absorption * (1.0 - np.exp(-absorption * length))
