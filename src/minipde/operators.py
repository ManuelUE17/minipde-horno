"""Second-order finite-difference operators on uniform 1D grids."""
import numpy as np

from minipde.linear_solvers import TridiagonalSystem

def _data(x, u, minimum):
    x, u = np.asarray(x, float), np.asarray(u, float)
    if x.ndim != 1 or u.ndim != 1 or x.shape != u.shape or x.size < minimum:
        raise ValueError("incompatible one-dimensional data")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(u)):
        raise ValueError("data must be finite")
    dx = np.diff(x)
    if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-12, atol=1e-14):
        raise ValueError("a strictly increasing uniform grid is required")
    return u, float(dx[0])

def first_derivative(x, u):
    u, h = _data(x, u, 3); out = np.empty_like(u)
    out[1:-1] = (u[2:] - u[:-2]) / (2*h)
    out[0] = (-3*u[0] + 4*u[1] - u[2]) / (2*h)
    out[-1] = (3*u[-1] - 4*u[-2] + u[-3]) / (2*h)
    return out

def second_derivative(x, u):
    u, h = _data(x, u, 4); out = np.empty_like(u); h2 = h*h
    out[1:-1] = (u[:-2] - 2*u[1:-1] + u[2:]) / h2
    out[0] = (2*u[0] - 5*u[1] + 4*u[2] - u[3]) / h2
    out[-1] = (2*u[-1] - 5*u[-2] + 4*u[-3] - u[-4]) / h2
    return out


# ---------------------------------------------------------------------------
# Actividad 1: operador de difusión conservativo con conductividad variable
# ---------------------------------------------------------------------------

INTERFACE_MEANS = ("harmonic", "arithmetic")


def interface_conductivity(k_nodes, mean: str = "harmonic") -> np.ndarray:
    """Conductividad en las caras x_{i+1/2} a partir de los valores nodales.

    mean = "harmonic":   2 k_i k_{i+1} / (k_i + k_{i+1})  (resistencias en serie)
    mean = "arithmetic": (k_i + k_{i+1}) / 2
    """
    k = np.asarray(k_nodes, dtype=float)
    if k.ndim != 1 or k.size < 2:
        raise ValueError("k_nodes must be a 1D array with at least 2 values")
    if not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("conductivity must be finite and strictly positive")
    left, right = k[:-1], k[1:]
    if mean == "harmonic":
        return 2.0 * left * right / (left + right)
    if mean == "arithmetic":
        return 0.5 * (left + right)
    raise ValueError(f"unknown mean {mean!r}; use one of {INTERFACE_MEANS}")


def _uniform_spacing(x) -> float:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite 1D grid with at least 3 nodes")
    dx = np.diff(x)
    if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-12, atol=1e-14):
        raise ValueError("a strictly increasing uniform grid is required")
    return float(dx[0])


def diffusion_system(x, k_faces, q_nodes):
    """Ensambla las filas interiores del balance de flujos (forma conservativa).

    Para cada nodo interior i = 1, ..., N-2, con G = k_cara / dx [W/(m^2 K)]:

        -G_{i-1/2} u_{i-1} + (G_{i-1/2} + G_{i+1/2}) u_i - G_{i+1/2} u_{i+1} = q_i dx

    Cada fila es el balance de energía de la celda i en W/m^2. Las filas de
    los extremos (0 y N-1) se dejan a cero: las imponen las condiciones de
    contorno. Devuelve (system, dx).
    """
    dx = _uniform_spacing(x)
    n = np.asarray(x).size
    k_faces = np.asarray(k_faces, dtype=float)
    q = np.asarray(q_nodes, dtype=float)
    if k_faces.shape != (n - 1,):
        raise ValueError("k_faces must have one value per face (N-1)")
    if not np.all(np.isfinite(k_faces)) or np.any(k_faces <= 0):
        raise ValueError("face conductivities must be finite and strictly positive")
    if q.shape != (n,) or not np.all(np.isfinite(q)):
        raise ValueError("q_nodes must be finite with one value per node")

    G = k_faces / dx
    lower, diag, upper, rhs = np.zeros(n - 1), np.zeros(n), np.zeros(n - 1), np.zeros(n)
    i = np.arange(1, n - 1)
    lower[i - 1] = -G[i - 1]          # A[i, i-1]
    diag[i] = G[i - 1] + G[i]         # A[i, i]
    upper[i] = -G[i]                  # A[i, i+1]
    rhs[i] = q[i] * dx
    return TridiagonalSystem(lower, diag, upper, rhs), dx
