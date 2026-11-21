"""
mesh.py
-------
Generación de mallas unidimensionales para métodos numéricos
en ecuaciones diferenciales.
"""

import numbers

import numpy as np


def uniform_mesh(a, b, N):
    """
    Genera una malla unidimensional equiespaciada en el intervalo [a, b].

    Parámetros
    ----------
    a : float
        Extremo izquierdo del dominio.
    b : float
        Extremo derecho del dominio (debe cumplirse b > a).
    N : int
        Número total de puntos de la malla, incluidos los dos extremos (N >= 2).

    Devuelve
    --------
    x : numpy.ndarray de forma (N,)
        Nodos de la malla:  x_i = a + i*h,  i = 0, 1, ..., N-1,
        con paso  h = (b - a) / (N - 1).
        Se cumple exactamente x[0] = a y x[-1] = b.

    Ejemplo
    -------
    >>> uniform_mesh(0.0, 1.0, 5)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    # --- Comprobaciones de los argumentos ---
    if isinstance(N, bool) or not isinstance(N, numbers.Integral):
        raise TypeError(f"N debe ser un entero; se recibió {type(N).__name__}.")
    if N < 2:
        raise ValueError(
            f"N debe ser >= 2 (al menos los dos extremos); se recibió N = {N}."
        )
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError("Los extremos a y b deben ser números finitos.")
    if b <= a:
        raise ValueError(f"Se requiere b > a; se recibió a = {a}, b = {b}.")

    # --- Construcción de la malla ---
    # np.linspace calcula a + i*h y fija el último nodo exactamente en b,
    # evitando errores de redondeo en el extremo derecho.
    return np.linspace(a, b, int(N))


if __name__ == "__main__":
    # Ejemplo de uso: malla de 5 puntos en [0, 1]
    a, b, N = 0.0, 1.0, 5
    x = uniform_mesh(a, b, N)
    h = x[1] - x[0]

    print(f"Dominio: [{a}, {b}],  N = {N} puntos,  {N - 1} intervalos")
    print("Nodos x:", x)
    print("Paso h =", h)