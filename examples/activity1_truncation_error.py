"""Actividad 1 · Error de truncamiento del esquema conservativo (Fase 2).

Desarrolla en serie de Taylor el operador discreto

    L_D u_i = -[ k_{i+1/2} (u_{i+1} - u_i) - k_{i-1/2} (u_i - u_{i-1}) ] / Dx^2

y lo compara con el operador exacto -(k u')' para tres formas de calcular
la conductividad en las caras: valor exacto en el punto medio, media
aritmética y media armónica. Imprime el término principal del error de
truncamiento tau = L_D u - (-(k u')'), que debe ser O(Dx^2).

Uso, desde la raíz del repositorio (requiere sympy):
    python examples/activity1_truncation_error.py
"""
import sympy as sp


def main():
    x, d = sp.symbols("x Delta_x", positive=True)
    k, u = sp.Function("k"), sp.Function("u")
    exact = -sp.diff(k(x) * sp.diff(u(x), x), x)

    def discrete(k_plus, k_minus):
        return -(k_plus * (u(x + d) - u(x)) - k_minus * (u(x) - u(x - d))) / d**2

    means = {
        "punto medio k(x_{i+1/2})": (k(x + d / 2), k(x - d / 2)),
        "media aritmética": ((k(x) + k(x + d)) / 2, (k(x) + k(x - d)) / 2),
        "media armónica": (2 * k(x) * k(x + d) / (k(x) + k(x + d)),
                           2 * k(x) * k(x - d) / (k(x) + k(x - d))),
    }
    for name, (kp, km) in means.items():
        tau = sp.series(discrete(kp, km) - exact, d, 0, 3).removeO().doit()
        tau = sp.factor(sp.expand(sp.simplify(tau)))
        print(f"{name}:\n  tau = {tau}\n")


if __name__ == "__main__":
    main()
