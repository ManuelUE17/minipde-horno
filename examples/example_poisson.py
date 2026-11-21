"""
Ejemplo del final de los apuntes

        -u'' = pi^2 sin(pi x),   0 < x < 1,   u(0) = 0,   u(1) = 0

Solución exacta:
        u(x)   = sin(pi x)
        u'(x)  = pi cos(pi x)
        u''(x) = -pi^2 sin(pi x)   ->   -u'' = pi^2 sin(pi x)  ✓

El script:
  1) resuelve con N = 11 y compara punto a punto con la solución exacta,
  2) hace un estudio de convergencia (debe salir orden 2),
  3) dibuja la solución y el error frente a h.

Usa las funciones de minipde.poisson (src/minipde/poisson.py).
"""

import numpy as np
import matplotlib.pyplot as plt

from minipde.poisson import resolver_dirichlet, estudio_convergencia

# ---------------- Datos del problema -----------------------------------------
a, b = 0.0, 1.0
alpha, beta = 0.0, 0.0                       # u(0) = 0, u(1) = 0
f = lambda x: np.pi**2 * np.sin(np.pi * x)   # término fuente
u_exacta = lambda x: np.sin(np.pi * x)       # solución exacta
N = 11                                       # puntos de la malla
lista_N = [11, 21, 41, 81, 161, 321]         # mallas para la convergencia
# -----------------------------------------------------------------------------


def main():
    # 1) Solución con N puntos
    x, u = resolver_dirichlet(f, a, b, alpha, beta, N)

    print("=" * 62)
    print(f"-u'' = pi^2 sin(pi x),  u(0) = {alpha},  u(1) = {beta},  N = {N}")
    print("=" * 62)
    print(f"{'i':>3} {'x_i':>8} {'u_i (DF)':>14} {'u(x_i) exacta':>14} {'error':>12}")
    for i in range(N):
        ue = u_exacta(x[i])
        print(f"{i:3d} {x[i]:8.3f} {u[i]:14.8f} {ue:14.8f} {abs(u[i] - ue):12.2e}")
    print(f"\nError máximo: {np.max(np.abs(u - u_exacta(x))):.4e}")

    # 2) Estudio de convergencia
    hs, errores, ordenes = estudio_convergencia(
        lambda n: resolver_dirichlet(f, a, b, alpha, beta, n), u_exacta, lista_N)

    print("\nEstudio de convergencia")
    print(f"{'N':>6} {'h':>12} {'error max':>14} {'orden':>8}")
    for n, h, e, p in zip(lista_N, hs, errores, ordenes):
        p_txt = "-" if np.isnan(p) else f"{p:.3f}"
        print(f"{n:6d} {h:12.5e} {e:14.6e} {p_txt:>8}")

    # 3) Gráficas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    x_fino = np.linspace(a, b, 400)
    ax1.plot(x_fino, u_exacta(x_fino), "-", label="Exacta  sin(πx)")
    ax1.plot(x, u, "o", label=f"Diferencias finitas (N = {N})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("u(x)")
    ax1.set_title("−u'' = π² sin(πx),  u(0) = u(1) = 0")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.loglog(hs, errores, "o-", label="error máximo")
    ax2.loglog(hs, hs**2, "k--", label="referencia O(h²)")
    ax2.set_xlabel("h")
    ax2.set_ylabel("error máximo")
    ax2.set_title("Convergencia")
    ax2.legend()
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig("example_poisson.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()