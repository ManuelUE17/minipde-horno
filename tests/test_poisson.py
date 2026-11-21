"""
Tests de minipde.poisson   (ejecutar con:  pytest)

Ideas que se comprueban:
  * La malla y las condiciones de contorno se construyen bien.
  * Exactitud: la diferencia centrada de u'' es EXACTA para polinomios de
    grado <= 3, así que con esas soluciones el error debe ser ~1e-12.
  * Ejemplo de los apuntes: -u'' = pi^2 sin(pi x), u(0) = u(1) = 0.
  * Orden de convergencia observado (Dirichlet: 2; Neumann: 1, 2, 2).
  * Errores de entrada (N pequeño, a >= b, método desconocido).
"""

import numpy as np
import pytest

from minipde.poisson import (
    METODOS_NEUMANN,
    estudio_convergencia,
    malla_uniforme,
    orden_convergencia,
    resolver_dirichlet,
    resolver_neumann_dirichlet,
)

TOL_EXACTO = 1e-10  # tolerancia para casos en los que el método es exacto


# -----------------------------------------------------------------------------
# Datos de prueba
# -----------------------------------------------------------------------------
# Ejemplo de los apuntes: u = sin(pi x)
f_seno = lambda x: np.pi**2 * np.sin(np.pi * x)
u_seno = lambda x: np.sin(np.pi * x)

# Caso para Neumann con f(0) != 0: u = cos(pi x), u'(0) = 0, u(1) = -1
f_coseno = lambda x: np.pi**2 * np.cos(np.pi * x)
u_coseno = lambda x: np.cos(np.pi * x)


# =============================================================================
# Malla
# =============================================================================
def test_malla_uniforme_extremos_y_paso():
    x, h = malla_uniforme(0.0, 2.0, 5)
    np.testing.assert_allclose(x, [0.0, 0.5, 1.0, 1.5, 2.0])
    assert h == pytest.approx(0.5)


@pytest.mark.parametrize("N", [0, 1, 2, 3.5])
def test_malla_N_no_valido(N):
    with pytest.raises(ValueError):
        malla_uniforme(0.0, 1.0, N)


def test_malla_intervalo_no_valido():
    with pytest.raises(ValueError):
        malla_uniforme(1.0, 0.0, 11)


# =============================================================================
# Dirichlet
# =============================================================================
def test_dirichlet_tamanos_y_contorno():
    a, b, alpha, beta, N = -1.0, 2.0, 3.0, -4.0, 17
    x, u = resolver_dirichlet(f_seno, a, b, alpha, beta, N)
    assert x.shape == (N,) and u.shape == (N,)
    assert x[0] == a and x[-1] == b
    assert u[0] == pytest.approx(alpha)
    assert u[-1] == pytest.approx(beta)


def test_dirichlet_exacto_para_parabola():
    # u = x(1 - x)  ->  -u'' = 2,  u(0) = u(1) = 0
    x, u = resolver_dirichlet(lambda x: 2.0, 0.0, 1.0, 0.0, 0.0, 7)
    np.testing.assert_allclose(u, x * (1 - x), atol=TOL_EXACTO)


def test_dirichlet_exacto_para_cubica():
    # u = x^3  ->  -u'' = -6x,  u(0) = 0,  u(1) = 1
    x, u = resolver_dirichlet(lambda x: -6.0 * x, 0.0, 1.0, 0.0, 1.0, 9)
    np.testing.assert_allclose(u, x**3, atol=TOL_EXACTO)


def test_dirichlet_ejemplo_apuntes_N11():
    # Valor de referencia del error máximo con N = 11 (h = 0.1)
    x, u = resolver_dirichlet(f_seno, 0.0, 1.0, 0.0, 0.0, 11)
    error = np.max(np.abs(u - u_seno(x)))
    assert error == pytest.approx(8.2654e-3, rel=1e-3)


def test_dirichlet_ejemplo_apuntes_simetria():
    # El problema es simétrico respecto de x = 1/2, la solución discreta también
    x, u = resolver_dirichlet(f_seno, 0.0, 1.0, 0.0, 0.0, 21)
    np.testing.assert_allclose(u, u[::-1], atol=1e-12)


def test_dirichlet_orden_2():
    _, _, ordenes = estudio_convergencia(
        lambda n: resolver_dirichlet(f_seno, 0.0, 1.0, 0.0, 0.0, n),
        u_seno, [11, 21, 41, 81])
    np.testing.assert_allclose(ordenes[1:], 2.0, atol=0.05)


# =============================================================================
# Neumann a la izquierda + Dirichlet a la derecha
# =============================================================================
@pytest.mark.parametrize("metodo", METODOS_NEUMANN)
def test_neumann_tamanos_y_contorno(metodo):
    N = 15
    x, u = resolver_neumann_dirichlet(f_coseno, 0.0, 1.0, 0.0, -1.0, N, metodo)
    assert x.shape == (N,) and u.shape == (N,)  # sin el punto fantasma
    assert u[-1] == pytest.approx(-1.0)


@pytest.mark.parametrize("metodo", METODOS_NEUMANN)
def test_neumann_exacto_para_recta(metodo):
    # u = 2x + 1  ->  -u'' = 0,  u'(0) = 2,  u(1) = 3   (todos los métodos exactos)
    x, u = resolver_neumann_dirichlet(lambda x: 0.0, 0.0, 1.0, 2.0, 3.0, 6, metodo)
    np.testing.assert_allclose(u, 2 * x + 1, atol=TOL_EXACTO)


@pytest.mark.parametrize("metodo", ["orden2", "fantasma"])
def test_neumann_exacto_para_parabola(metodo):
    # u = x^2 - x  ->  -u'' = -2,  u'(0) = -1,  u(1) = 0
    # Las fórmulas de orden 2 son exactas para parábolas; la de orden 1 no.
    x, u = resolver_neumann_dirichlet(lambda x: -2.0, 0.0, 1.0, -1.0, 0.0, 8, metodo)
    np.testing.assert_allclose(u, x**2 - x, atol=TOL_EXACTO)


def test_neumann_orden1_no_exacto_para_parabola():
    x, u = resolver_neumann_dirichlet(lambda x: -2.0, 0.0, 1.0, -1.0, 0.0, 8, "orden1")
    assert np.max(np.abs(u - (x**2 - x))) > 1e-3


@pytest.mark.parametrize(
    "metodo, orden_esperado, tol",
    [("orden1", 1.0, 0.05), ("orden2", 2.0, 0.1), ("fantasma", 2.0, 0.05)],
)
def test_neumann_orden_convergencia(metodo, orden_esperado, tol):
    # Caso con f(0) != 0 para que se vea el orden real de cada fórmula.
    # "orden2" tarda más en estabilizarse, por eso se usan mallas finas.
    _, _, ordenes = estudio_convergencia(
        lambda n: resolver_neumann_dirichlet(f_coseno, 0.0, 1.0, 0.0, -1.0, n, metodo),
        u_coseno, [161, 321, 641])
    assert ordenes[-1] == pytest.approx(orden_esperado, abs=tol)


def test_fantasma_igual_a_orden1_si_f_se_anula_en_a():
    # Con u = sin(pi x): f(0) = 0, así que la corrección -(h/2) f(0) es nula
    # y el punto fantasma da el mismo sistema que la fórmula de orden 1.
    args = (f_seno, 0.0, 1.0, np.pi, 0.0, 21)
    _, u1 = resolver_neumann_dirichlet(*args, metodo="orden1")
    _, uf = resolver_neumann_dirichlet(*args, metodo="fantasma")
    np.testing.assert_allclose(u1, uf, atol=1e-12)


def test_neumann_metodo_desconocido():
    with pytest.raises(ValueError):
        resolver_neumann_dirichlet(f_coseno, 0.0, 1.0, 0.0, -1.0, 11, "orden3")


# =============================================================================
# Utilidades de convergencia
# =============================================================================
def test_orden_convergencia_datos_sinteticos():
    hs = np.array([0.1, 0.05, 0.025])
    ordenes = orden_convergencia(hs, 3.0 * hs**2)  # error = C h^2
    assert np.isnan(ordenes[0])
    np.testing.assert_allclose(ordenes[1:], 2.0)


def test_estudio_convergencia_devuelve_h_correcto():
    hs, errores, ordenes = estudio_convergencia(
        lambda n: resolver_dirichlet(f_seno, 0.0, 1.0, 0.0, 0.0, n),
        u_seno, [11, 21])
    np.testing.assert_allclose(hs, [0.1, 0.05])
    assert errores.shape == (2,) and ordenes.shape == (2,)
    assert errores[1] < errores[0]