"""Actividad 1 · Comprobación simbólica del caso de verificación.

Deduce con SymPy la fuente q(x) y el coeficiente B de la solución

    u_m(x) = u0 + A x + C x^2 + B ln(k(x) / k_m),     k(x) = k_m + beta x,

y comprueba que reproduce los datos físicos elegidos:
q(0) = 0, q(L) = q_L y la condición Robin con u_inf = 1300 K.

Uso, desde la raíz del repositorio (requiere sympy):
    python examples/activity1_manufactured_solution.py
"""
import sympy as sp

# Datos del caso de verificación (iguales al caso físico salvo q)
L = sp.Rational(1, 100)   # espesor [m]
K_M, K_C = 15, 2          # conductividad del acero (x=0) y de la ZrO2 (x=L) [W/(m K)]
U0 = 400                  # temperatura de la cara refrigerada [K]
H = 1000                  # coeficiente de convección [W/(m^2 K)]
U_INF = 1300              # temperatura del gas [K]
Q_L = 2 * 10**7           # fuente en x = L [W/m^3]


def main():
    x, B = sp.symbols("x B")
    beta = sp.Rational(K_C - K_M) / L          # k'(x) [W/(m^2 K)]
    k = K_M + beta * x
    C = Q_L / (-4 * beta * L)                  # impone q(L) = Q_L
    A = 2 * C * K_M / (-beta)                  # impone q(0) = 0
    u = U0 + A * x + C * x**2 + B * sp.log(k / K_M)

    # Fuente: q = -(k u')'. El término en B desaparece (k u' constante).
    q = sp.simplify(-sp.diff(k * sp.diff(u, x), x))

    # Condición Robin: -k(L) u'(L) = h [u(L) - u_inf]  ->  despejar B
    robin = u.subs(x, L) + (k * sp.diff(u, x)).subs(x, L) / H - U_INF
    B_val = sp.solve(robin, B)[0]
    u = u.subs(B, B_val)

    print(f"q(x) = {q}  [W/m^3]")
    print(f"A = {float(A):.4f} K/m")
    print(f"C = {float(C):.4f} K/m^2")
    print(f"B = {float(B_val):.4f} K")
    print(f"u(0) = {float(u.subs(x, 0)):.4f} K   (debe ser {U0})")
    print(f"u(L) = {float(u.subs(x, L)):.4f} K")
    print(f"q(0) = {float(q.subs(x, 0)):.4e} W/m^3   (debe ser 0)")
    print(f"q(L) = {float(q.subs(x, L)):.4e} W/m^3   (debe ser {Q_L:.4e})")
    residuo = -(k * sp.diff(u, x)).subs(x, L) - H * (u.subs(x, L) - U_INF)
    print(f"Residuo de la condición Robin = {float(residuo):.2e}   (debe ser 0)")


if __name__ == "__main__":
    main()
