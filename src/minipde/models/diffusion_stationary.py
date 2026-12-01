"""Difusión estacionaria 1D con conductividad variable (Actividad 1).

Problema:
    -d/dx [ k(x) du/dx ] = q(x),     0 < x < L
    u(0) = u0                        (Dirichlet)
    -k(L) u'(L) = h [u(L) - u_inf]   (Robin)

Aquí irán:
- La definición del problema (L, k, q, u0, h, u_inf) y su validación.
- El ensamblaje del sistema tridiagonal A u = b.
- La resolución (SciPy y Thomas de MiniPDE).
"""
