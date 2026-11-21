"""
Ejemplo 2 de los apuntes

        -u''(x) = 1,   0 < x < 1,   u(0) = 0,   u(1) = 1

Solución exacta (integrando dos veces):
        u''(x) = -1
        u'(x)  = -x + c1
        u(x)   = -x^2/2 + c1 x + c2
        u(0) = 0  ->  c2 = 0
        u(1) = 1  ->  -1/2 + c1 = 1  ->  c1 = 3/2
        =>  u(x) = -x^2/2 + 3x/2 = x (3 - x) / 2

¿Qué se espera?
    El error de truncamiento de la diferencia centrada es
        (u(x+h) - 2u(x) + u(x-h)) / h^2 - u''(x) = (h^2 / 12) u''''(xi)
    Aquí u es una parábola -> u'''' = 0 -> el esquema es EXACTO en los nodos
    para cualquier N. El único error que queda es el de redondeo del
    ordenador (~1e-16), que crece al refinar la malla (aprox. como 1/h^2)
    porque la matriz está peor condicionada cuanto más grande es.
    Por eso aquí NO tiene sentido calcular un "orden de convergencia".

El script:
  1) resuelve con N = 11 y compara punto a punto con la solución exacta,
  2) calcula el error para varias mallas (debe ser del orden del redondeo),
  3) dibuja la solución y el error frente a h.

Usa las funciones de minipde.poisson (src/minipde/poisson.py).
"""

import numpy as np
import matplotlib.pyplot as plt

from minipde.poisson import resolver_dirichlet, estudio_convergencia

# ---------------- Datos del problema -----------------------------------------
a, b = 0.0, 1.0
alpha, beta = 0.0, 1.0                    # u(0) = 0, u(1) = 1
f = lambda x: 1.0                         # término fuente constante
u_exacta = lambda x: x * (3.0 - x) / 2.0  # solución exacta
N = 11                                    # puntos de la malla
lista_N = [3, 5, 11, 21, 41, 81, 161, 321, 641, 1281]
# -----------------------------------------------------------------------------


def main():
    # 1) Solución con N puntos
    x, u = resolver_dirichlet(f, a, b, alpha, beta, N)

    print("=" * 62)
    print(f"-u'' = 1,  u(0) = {alpha},  u(1) = {beta},  N = {N}")
    print("=" * 62)
    print(f"{'i':>3} {'x_i':>8} {'u_i (DF)':>14} {'u(x_i) exacta':>14} {'error':>12}")
    for i in range(N):
        ue = u_exacta(x[i])
        print(f"{i:3d} {x[i]:8.3f} {u[i]:14.8f} {ue:14.8f} {abs(u[i] - ue):12.2e}")
    print(f"\nError máximo: {np.max(np.abs(u - u_exacta(x))):.4e}")

    # 2) Error para varias mallas (solo h y error; el "orden" no tiene sentido
    #    porque el error es de redondeo, no de discretización).
    #    En las mallas más gruesas el error sale exactamente 0 y el cálculo del
    #    orden dentro de estudio_convergencia hace log(0/0): np.errstate evita
    #    que numpy muestre esos avisos. El orden se descarta (_).
    with np.errstate(divide="ignore", invalid="ignore"):
        hs, errores, _ = estudio_convergencia(
            lambda n: resolver_dirichlet(f, a, b, alpha, beta, n), u_exacta, lista_N)

    print("\nError frente a la malla (épsilon de máquina = "
          f"{np.finfo(float).eps:.2e})")
    print(f"{'N':>6} {'h':>12} {'error max':>14}")
    for n, h, e in zip(lista_N, hs, errores):
        print(f"{n:6d} {h:12.5e} {e:14.6e}")
    print("\nEl método es exacto para este problema (u'''' = 0): el error que "
          "queda es solo de redondeo y crece al refinar la malla.")

    # 3) Gráficas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    x_fino = np.linspace(a, b, 400)
    ax1.plot(x_fino, u_exacta(x_fino), "-", label="Exacta  x(3 − x)/2")
    ax1.plot(x, u, "o", label=f"Diferencias finitas (N = {N})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("u(x)")
    ax1.set_title("−u'' = 1,  u(0) = 0,  u(1) = 1")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Los errores exactamente 0 (mallas muy gruesas) no se pueden pintar en log
    mascara = errores > 0
    eps = np.finfo(float).eps
    ax2.loglog(hs[mascara], errores[mascara], "o-", label="error máximo")
    ax2.loglog(hs, eps / hs**2, "k--", label="ε / h²  (tendencia del redondeo)")
    ax2.axhline(eps, color="gray", linestyle=":", label="ε de máquina")
    ax2.set_xlabel("h")
    ax2.set_ylabel("error máximo")
    ax2.set_title("Error: solo redondeo")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig("example_poisson2.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()