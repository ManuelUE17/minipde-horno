"""
test_mesh.py
------------
Tests de la función uniform_mesh del módulo mesh.py.

Estructura del proyecto:
    proyecto/
    ├── pytest.ini
    ├── src/
    │   └── minipde/
    │       ├── __init__.py
    │       └── mesh.py
    └── test/
        └── test_mesh.py

Ejecución (desde la carpeta raíz del proyecto o cualquier subcarpeta):
    pytest -v
"""

import numpy as np
import pytest

from minipde.mesh import uniform_mesh


# ----------------------------------------------------------------------
# 1. Casos correctos: la malla tiene las propiedades esperadas
# ----------------------------------------------------------------------

def test_ejemplo_basico():
    """Malla de 5 puntos en [0, 1]: nodos conocidos de antemano."""
    x = uniform_mesh(0.0, 1.0, 5)
    esperado = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(x, esperado)


@pytest.mark.parametrize("a, b, N", [
    (0.0, 1.0, 5),
    (-2.0, 3.0, 11),
    (0.0, 0.3, 4),       # caso sensible al redondeo
    (1.5, 1.6, 2),       # número mínimo de puntos
    (-10.0, -1.0, 1001), # dominio negativo y malla fina
])
def test_propiedades_generales(a, b, N):
    """Para varios dominios y tamaños se cumplen todas las propiedades."""
    x = uniform_mesh(a, b, N)
    h = (b - a) / (N - 1)

    # Tamaño y forma
    assert isinstance(x, np.ndarray)
    assert x.shape == (N,)

    # Los extremos coinciden EXACTAMENTE con a y b
    assert x[0] == a
    assert x[-1] == b

    # Equiespaciada: todas las distancias entre nodos valen h
    np.testing.assert_allclose(np.diff(x), h, rtol=1e-12, atol=1e-14)

    # Estrictamente creciente
    assert np.all(np.diff(x) > 0)

    # Fórmula teórica x_i = a + i*h
    i = np.arange(N)
    np.testing.assert_allclose(x, a + i * h, rtol=1e-12, atol=1e-14)


def test_numero_de_intervalos():
    """N puntos generan N-1 intervalos (fuente típica de errores)."""
    N = 11
    x = uniform_mesh(0.0, 2.0, N)
    assert len(np.diff(x)) == N - 1
    assert np.isclose(x[1] - x[0], 0.2)


def test_minimo_dos_puntos():
    """Con N = 2 la malla son solo los dos extremos."""
    x = uniform_mesh(3.0, 7.0, 2)
    np.testing.assert_array_equal(x, [3.0, 7.0])


def test_extremos_enteros():
    """Funciona si a y b son enteros y devuelve números reales."""
    x = uniform_mesh(0, 4, 5)
    assert np.issubdtype(x.dtype, np.floating)
    np.testing.assert_allclose(x, [0.0, 1.0, 2.0, 3.0, 4.0])


def test_acepta_enteros_de_numpy():
    """N puede ser un entero de NumPy (p. ej. resultado de un cálculo)."""
    x = uniform_mesh(0.0, 1.0, np.int64(3))
    np.testing.assert_allclose(x, [0.0, 0.5, 1.0])


# ----------------------------------------------------------------------
# 2. Casos incorrectos: la función debe lanzar el error adecuado
# ----------------------------------------------------------------------

@pytest.mark.parametrize("N", [1, 0, -5])
def test_error_pocos_puntos(N):
    with pytest.raises(ValueError):
        uniform_mesh(0.0, 1.0, N)


@pytest.mark.parametrize("N", [2.5, 5.0, "5", None, True])
def test_error_N_no_entero(N):
    with pytest.raises(TypeError):
        uniform_mesh(0.0, 1.0, N)


@pytest.mark.parametrize("a, b", [
    (1.0, 0.0),  # extremos invertidos
    (2.0, 2.0),  # dominio de longitud cero
])
def test_error_dominio_invalido(a, b):
    with pytest.raises(ValueError):
        uniform_mesh(a, b, 5)


@pytest.mark.parametrize("a, b", [
    (0.0, np.inf),
    (-np.inf, 1.0),
    (0.0, np.nan),
])
def test_error_extremos_no_finitos(a, b):
    with pytest.raises(ValueError):
        uniform_mesh(a, b, 5)