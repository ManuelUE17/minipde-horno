"""
Diferencias finitas para el problema de contorno 1D (Poisson 1D)

        -u''(x) = f(x),     a < x < b

Malla uniforme de N puntos:
        x_i = a + i*h,   i = 0, 1, ..., N-1,   h = (b - a) / (N - 1)

Segunda derivada centrada (error O(h^2)):
        u''(x_i) ≈ (u_{i+1} - 2 u_i + u_{i-1}) / h^2

Como la ecuación es  -u'' = f,  en cada nodo interior queda:
        (-u_{i-1} + 2 u_i - u_{i+1}) / h^2 = f(x_i),    i = 1, ..., N-2
        -> N-2 ecuaciones para N incógnitas

Las 2 ecuaciones que faltan salen de las condiciones de contorno (c.c.).

Funciones públicas
------------------
malla_uniforme              -> nodos x_i y paso h
resolver_dirichlet          -> u(a) = alpha,  u(b) = beta
resolver_neumann_dirichlet  -> u'(a) = alpha, u(b) = beta  (3 métodos)
orden_convergencia          -> orden observado a partir de (h, error)
estudio_convergencia        -> error máximo y orden para varios N
"""

import numpy as np

METODOS_NEUMANN = ("orden1", "orden2", "fantasma")


# =============================================================================
# Utilidades internas
# =============================================================================
def _comprobar_datos(a, b, N):
    """Comprueba que el intervalo y el número de puntos tienen sentido."""
    if not b > a:
        raise ValueError(f"Se necesita a < b (recibido a={a}, b={b}).")
    if int(N) != N or N < 3:
        raise ValueError(f"N debe ser un entero >= 3 (recibido N={N}).")


def _fila_edo(A, F, k, h, valor_f):
    """Escribe en la fila k la ecuación (-u_{k-1} + 2 u_k - u_{k+1}) / h^2 = f."""
    A[k, k - 1] = -1.0 / h**2
    A[k, k] = 2.0 / h**2
    A[k, k + 1] = -1.0 / h**2
    F[k] = valor_f


# =============================================================================
# Malla
# =============================================================================
def malla_uniforme(a, b, N):
    """Devuelve los N nodos equiespaciados de [a, b] y el paso h."""
    _comprobar_datos(a, b, N)
    N = int(N)
    x = np.linspace(a, b, N)
    h = (b - a) / (N - 1)
    return x, h


# =============================================================================
# Dirichlet en los dos extremos:  u(a) = alpha,  u(b) = beta
# =============================================================================
def resolver_dirichlet(f, a, b, alpha, beta, N):
    """Resuelve -u'' = f en (a, b) con u(a) = alpha y u(b) = beta.

    Parámetros
    ----------
    f : función de x (el término fuente)
    a, b : extremos del intervalo (a < b)
    alpha, beta : valores de u en a y en b
    N : número de puntos de la malla (incluidos los extremos), N >= 3

    Devuelve
    --------
    x : array (N,) con los nodos
    u : array (N,) con la solución aproximada en los nodos
    """
    x, h = malla_uniforme(a, b, N)
    N = len(x)

    A = np.zeros((N, N))
    F = np.zeros(N)

    # Fila 0: la c.c. SUSTITUYE a la ecuación  ->  u_0 = alpha
    A[0, 0] = 1.0
    F[0] = alpha

    # Filas 1 .. N-2: ecuación diferencial discretizada
    for i in range(1, N - 1):
        _fila_edo(A, F, i, h, f(x[i]))

    # Fila N-1: u_{N-1} = beta
    A[N - 1, N - 1] = 1.0
    F[N - 1] = beta

    u = np.linalg.solve(A, F)
    return x, u


# =============================================================================
# Neumann a la izquierda y Dirichlet a la derecha:  u'(a) = alpha,  u(b) = beta
# =============================================================================
def resolver_neumann_dirichlet(f, a, b, alpha, beta, N, metodo="fantasma"):
    """Resuelve -u'' = f en (a, b) con u'(a) = alpha y u(b) = beta.

    metodo
    ------
    "orden1"   : (u_1 - u_0) / h = alpha                    -> error O(h)
    "orden2"   : (-3 u_0 + 4 u_1 - u_2) / (2h) = alpha      -> error O(h^2)
    "fantasma" : (u_1 - u_{-1}) / (2h) = alpha              -> error O(h^2)
                 u_{-1} es una incógnita extra (punto fantasma en x = a - h)
                 y la EDO se impone también en x_0.

    Nota: si se elimina u_{-1} en el método del punto fantasma queda
          (u_1 - u_0)/h = alpha - (h/2) f(a),
    es decir, la fórmula de orden 1 corregida con u''(a) = -f(a).
    Por eso, si f(a) = 0, "orden1" y "fantasma" dan exactamente lo mismo.

    Devuelve
    --------
    x : array (N,) con los nodos
    u : array (N,) con la solución aproximada (sin el punto fantasma)
    """
    if metodo not in METODOS_NEUMANN:
        raise ValueError(f"metodo debe ser uno de {METODOS_NEUMANN} (recibido '{metodo}').")

    x, h = malla_uniforme(a, b, N)
    N = len(x)

    if metodo in ("orden1", "orden2"):
        # Incógnitas: [u_0, u_1, ..., u_{N-1}]  ->  N incógnitas
        A = np.zeros((N, N))
        F = np.zeros(N)

        # Fila 0: la c.c. de Neumann SUSTITUYE a la ecuación en x_0
        if metodo == "orden1":
            A[0, 0] = -1.0 / h
            A[0, 1] = 1.0 / h
        else:  # "orden2"
            A[0, 0] = -3.0 / (2 * h)
            A[0, 1] = 4.0 / (2 * h)
            A[0, 2] = -1.0 / (2 * h)
        F[0] = alpha

        # Filas 1 .. N-2: EDO
        for i in range(1, N - 1):
            _fila_edo(A, F, i, h, f(x[i]))

        # Fila N-1: Dirichlet
        A[N - 1, N - 1] = 1.0
        F[N - 1] = beta

        return x, np.linalg.solve(A, F)

    # metodo == "fantasma"
    # Incógnitas: [u_{-1}, u_0, u_1, ..., u_{N-1}]  ->  N+1 incógnitas
    # El nodo i de la malla ocupa la posición k = i + 1 del vector.
    M = N + 1
    A = np.zeros((M, M))
    F = np.zeros(M)

    # Fila 0: c.c. de Neumann centrada (no sustituye, se AÑADE)
    A[0, 0] = -1.0 / (2 * h)  # coeficiente de u_{-1}
    A[0, 2] = 1.0 / (2 * h)   # coeficiente de u_1
    F[0] = alpha

    # Filas para i = 0 .. N-2: EDO (ahora también en x_0)
    for i in range(0, N - 1):
        _fila_edo(A, F, i + 1, h, f(x[i]))

    # Última fila: Dirichlet en x_{N-1}
    A[M - 1, M - 1] = 1.0
    F[M - 1] = beta

    sol = np.linalg.solve(A, F)
    return x, sol[1:]  # descartamos el punto fantasma u_{-1}


# =============================================================================
# Convergencia
# =============================================================================
def orden_convergencia(hs, errores):
    """Orden observado entre mallas consecutivas.

        p_k = log(e_{k-1} / e_k) / log(h_{k-1} / h_k)

    Devuelve un array del mismo tamaño que hs; el primer valor es NaN
    porque no hay malla anterior con la que comparar.
    """
    hs = np.asarray(hs, dtype=float)
    errores = np.asarray(errores, dtype=float)
    ordenes = np.full(len(hs), np.nan)
    ordenes[1:] = np.log(errores[:-1] / errores[1:]) / np.log(hs[:-1] / hs[1:])
    return ordenes


def estudio_convergencia(resolver, u_exacta, lista_N):
    """Resuelve para cada N de lista_N y compara con la solución exacta.

    Parámetros
    ----------
    resolver : función N -> (x, u)
               p. ej. lambda N: resolver_dirichlet(f, a, b, alpha, beta, N)
    u_exacta : función de x con la solución exacta
    lista_N  : lista de números de puntos, de menor a mayor

    Devuelve
    --------
    hs, errores, ordenes : arrays con el paso, el error máximo
                           max_i |u_i - u(x_i)| y el orden observado
    """
    hs, errores = [], []
    for N in lista_N:
        x, u = resolver(N)
        hs.append(x[1] - x[0])
        errores.append(np.max(np.abs(u - u_exacta(x))))
    hs = np.array(hs)
    errores = np.array(errores)
    return hs, errores, orden_convergencia(hs, errores)