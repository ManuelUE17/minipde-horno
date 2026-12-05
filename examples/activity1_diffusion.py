"""Actividad 1 · Script único que reproduce todas las figuras y tablas del informe.

Uso, desde la raíz del repositorio:
    python examples/activity1_diffusion.py

Genera en figures/ (la carpeta se crea si no existe):
  esquema_problema           esquema de la placa y de los dos casos
  verificacion_solucion      solución numérica frente a exacta y error en x
  convergencia_loglog        errores L-inf y L2 frente a dx, con pendiente 2
  diagnostico_variantes      medias de k y variantes de la condición Robin
  caso_fisico                perfil de temperatura y flujo de calor
  tabla_convergencia         estudio de convergencia (.csv y .md)
  tabla_diagnostico          comparación de variantes (.csv y .md)
  tabla_caso_fisico          caso físico: balance y refinamiento (.csv y .md)
"""
import csv
import runpy
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from minipde.models.activity1_cases import (
    FGMPlate,
    absorbed_heat_exact,
    physical_case,
    verification_case,
)
from minipde.models.diffusion_stationary import energy_balance, solve
from minipde.verification import l2_error, max_error, observed_order

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

# Datos de los casos (ver fase 1). El solver no conoce ninguno de estos valores.
PLATE = FGMPlate(length=0.01, k_metal=15.0, k_ceramic=2.0, u0=400.0, h=1000.0, u_inf=1300.0)
Q_WALL = 2e7                     # W/m^3, absorción lineal (verificación)
Q_SURFACE, ALPHA = 3e7, 300.0    # W/m^3 y 1/m, Beer-Lambert (caso físico)
SIZES = (21, 41, 81, 161)        # mallas del estudio de convergencia
SIZES_PHYS = (21, 41, 81, 161, 321)

# Estilo: tintas de texto neutras, rejilla discreta, paleta categórica fija
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")   # azul ordinal, de N=21 a N=161
plt.rcParams.update({
    "font.size": 9, "text.color": TXT, "axes.labelcolor": TXT, "axes.edgecolor": "#b0b0b0",
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 5.5,
    "legend.frameon": False, "mathtext.fontset": "dejavusans",
})


# ---------------------------------------------------------------------------
# Cálculos
# ---------------------------------------------------------------------------

def convergence_study(mean="harmonic", scheme="half_cell"):
    """Resuelve el caso de verificación en las mallas SIZES y mide todo."""
    problem, exact, _ = verification_case(PLATE, Q_WALL, scheme)
    rows = []
    for n in SIZES:
        sol = solve(problem, n, mean=mean, method="thomas")
        ref = solve(problem, n, mean=mean, method="scipy")
        ue = exact(sol.x)
        rows.append({
            "N": n, "dx_mm": sol.dx * 1e3,
            "e_inf": max_error(sol.u, ue), "e_l2": l2_error(sol.x, sol.u, ue),
            "residual": sol.residual_norm(), "balance": energy_balance(sol).defect,
            "thomas_vs_scipy": float(np.max(np.abs(sol.u - ref.u))),
        })
    dx = [r["dx_mm"] for r in rows]
    for key in ("e_inf", "e_l2"):
        p = observed_order(dx, [r[key] for r in rows])
        for r, value in zip(rows, [np.nan, *p]):
            r["p_" + key[2:]] = float(value)
    return rows


def physical_study():
    """Caso físico en mallas cada vez más finas: u(L), balance y orden estimado."""
    problem = physical_case(PLATE, Q_SURFACE, ALPHA)
    q_exact = absorbed_heat_exact(Q_SURFACE, ALPHA, PLATE.length)
    rows = []
    for n in SIZES_PHYS:
        sol = solve(problem, n)
        eb = energy_balance(sol)
        rows.append({"N": n, "dx_mm": sol.dx * 1e3, "u_L": sol.u[-1],
                     "q_gas": eb.q_gas / 1e3, "q_abs": eb.q_absorbed / 1e3,
                     "q_abs_exact": q_exact / 1e3, "q_coolant": eb.q_coolant / 1e3,
                     "balance": eb.defect, "p_uL": np.nan})
    # Orden estimado sin solución exacta: diferencias entre mallas sucesivas
    u_L = [r["u_L"] for r in rows]
    for i in range(2, len(rows)):
        rows[i]["p_uL"] = float(np.log2(abs(u_L[i - 2] - u_L[i - 1]) / abs(u_L[i - 1] - u_L[i])))
    return rows


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------

def write_table(rows, columns, name):
    """columns: lista de (clave, cabecera, formato). Escribe CSV y Markdown."""
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([c[1] for c in columns])
        for r in rows:
            writer.writerow([r[c[0]] for c in columns])
    lines = ["| " + " | ".join(c[1] for c in columns) + " |",
             "|" + "---|" * len(columns)]
    for r in rows:
        cells = ["—" if isinstance(r[k], float) and np.isnan(r[k]) else fmt.format(r[k])
                 for k, _, fmt in columns]
        lines.append("| " + " | ".join(cells) + " |")
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def dx_axis(ax, dx_mm):
    """Marcas del eje x en los dx realmente usados (sin notación científica)."""
    ax.set_xticks(dx_mm)
    ax.set_xticklabels([f"{d:g}".replace(".", ",") for d in dx_mm])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_verification():
    problem, exact, _ = verification_case(PLATE, Q_WALL)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    xf = np.linspace(0.0, PLATE.length, 400)
    ax1.plot(xf * 1e3, exact(xf), color=TXT2, lw=1.4, label="solución exacta $u_m$")
    sol = solve(problem, SIZES[0])
    ax1.plot(sol.x * 1e3, sol.u, "o", color=C_BLUE, mfc="white", mew=1.4,
             label=f"numérica, N = {SIZES[0]}")
    ax1.set(xlabel="$x$ (mm)", ylabel="$u$ (K)")
    ax1.set_title("(a) Solución", loc="left", fontsize=9)
    ax1.legend(loc="upper left")
    for n, color in zip(SIZES, RAMP):
        s = solve(problem, n)
        ax2.semilogy(s.x[1:] * 1e3, np.abs(s.u - exact(s.x))[1:], color=color, label=f"N = {n}")
    ax2.set(xlabel="$x$ (mm)", ylabel="$|u_i - u_m(x_i)|$ (K)")
    ax2.set_title("(b) Error en cada nodo", loc="left", fontsize=9)
    ax2.legend(loc="lower center", ncol=2)
    save(fig, "verificacion_solucion")


def figure_convergence(rows):
    dx = np.array([r["dx_mm"] for r in rows])
    e_inf = np.array([r["e_inf"] for r in rows])
    e_l2 = np.array([r["e_l2"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    ax.loglog(dx, e_inf, "o-", color=C_BLUE, label=r"$E_\infty$")
    ax.loglog(dx, e_l2, "s-", color=C_ORANGE, label=r"$E_{L2}$")
    ref = e_inf[-1] * (dx / dx[-1]) ** 2 * 1.6
    ax.loglog(dx, ref, "--", color=TXT2, lw=1.1, label=r"pendiente 2 ($\Delta x^2$)")
    ax.set(xlabel=r"$\Delta x$ (mm)", ylabel="error (K)")
    dx_axis(ax, dx)
    ax.legend(loc="upper left")
    save(fig, "convergencia_loglog")


def order_label(rows):
    """Orden observado para la leyenda: un valor si es estable, o el rango si cambia."""
    p = [r["p_inf"] for r in rows[1:]]
    fmt = lambda v: f"{v:.2f}".replace(".", ",")
    if abs(p[-1] - p[0]) > 0.1:
        return f"p = {fmt(p[0])} → {fmt(p[-1])}"
    return f"p ≈ {fmt(p[-1])}"


def figure_diagnostics(variants):
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    styles = [("o-", C_BLUE), ("s-", C_ORANGE), ("^-", C_AQUA), ("D-", C_YELLOW)]
    for (label, rows), (marker, color) in zip(variants, styles):
        ax.loglog([r["dx_mm"] for r in rows], [r["e_inf"] for r in rows],
                  marker, color=color, label=f"{label} ({order_label(rows)})")
    dx = np.array([r["dx_mm"] for r in variants[0][1]])
    e1 = variants[3][1][0]["e_inf"] * (dx / dx[0]) * 2.2
    e2 = variants[0][1][0]["e_inf"] * (dx / dx[0]) ** 2 * 0.55
    ax.loglog(dx, e1, ":", color=TXT2, lw=1.1, label=r"referencia: pendiente 1 ($\Delta x$)")
    ax.loglog(dx, e2, "--", color=TXT2, lw=1.1, label=r"referencia: pendiente 2 ($\Delta x^2$)")
    ax.set(xlabel=r"$\Delta x$ (mm)", ylabel=r"$E_\infty$ (K)")
    dx_axis(ax, dx)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)
    save(fig, "diagnostico_variantes")


def figure_physical():
    phys = solve(physical_case(PLATE, Q_SURFACE, ALPHA), 161)
    verif = solve(verification_case(PLATE, Q_WALL)[0], 161)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for sol, color, ls, label in ((verif, C_BLUE, "--", "absorción lineal (verificación)"),
                                  (phys, C_ORANGE, "-", "caso físico (Beer-Lambert)")):
        ax1.plot(sol.x * 1e3, sol.u, ls, color=color, label=label)
        xf = 0.5 * (sol.x[:-1] + sol.x[1:])
        flux_to_coolant = sol.k_faces / sol.dx * np.diff(sol.u) / 1e3   # -phi, kW/m^2
        ax2.plot(xf * 1e3, flux_to_coolant, ls, color=color, label=label)
    ax1.set(xlabel="$x$ (mm)", ylabel="$u$ (K)")
    ax1.set_title("(a) Temperatura", loc="left", fontsize=9)
    ax2.set(xlabel="$x$ (mm)", ylabel=r"$-\varphi = k\,du/dx$ (kW/m$^2$)")
    ax2.set_title("(b) Flujo de calor hacia el refrigerante", loc="left", fontsize=9)
    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower left", fontsize=8)
    save(fig, "caso_fisico")


# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(exist_ok=True)
    runpy.run_path(str(Path(__file__).with_name("activity1_schematic.py")), run_name="__main__")

    # 1. Estudio de convergencia (media armónica, Robin de media celda)
    rows = convergence_study()
    write_table(rows, [
        ("N", "N", "{:d}"), ("dx_mm", "Δx (mm)", "{:.4f}"),
        ("e_inf", "E∞ (K)", "{:.4e}"), ("e_l2", "E_L2 (K)", "{:.4e}"),
        ("p_inf", "p∞", "{:.3f}"), ("p_l2", "p_L2", "{:.3f}"),
        ("residual", "Residuo relativo", "{:.1e}"), ("balance", "Defecto de balance", "{:.1e}"),
        ("thomas_vs_scipy", "Máx. dif. Thomas-SciPy (K)", "{:.1e}"),
    ], "tabla_convergencia")

    # 2. Diagnóstico: medias de k y variantes de la condición Robin
    variants = [
        ("Armónica + Robin media celda", rows),
        ("Aritmética + Robin media celda", convergence_study(mean="arithmetic")),
        ("Armónica + Robin 3 puntos", convergence_study(scheme="one_sided")),
        ("Armónica + Robin directa", convergence_study(scheme="backward")),
    ]
    diag_rows = []
    for label, vr in variants:
        d = {"variant": label, "p_inf": vr[-1]["p_inf"], "balance": vr[-1]["balance"]}
        d.update({f"e{r['N']}": r["e_inf"] for r in vr})
        diag_rows.append(d)
    write_table(diag_rows, [("variant", "Variante", "{}")]
                + [(f"e{n}", f"E∞ N={n} (K)", "{:.4f}") for n in SIZES]
                + [("p_inf", "p∞ (81→161)", "{:.3f}"),
                   ("balance", f"Defecto de balance (N={SIZES[-1]})", "{:.1e}")],
                "tabla_diagnostico")

    # 3. Caso físico
    phys_rows = physical_study()
    write_table(phys_rows, [
        ("N", "N", "{:d}"), ("u_L", "u(L) (K)", "{:.4f}"), ("p_uL", "Orden estimado de u(L)", "{:.3f}"),
        ("q_gas", "Q_gas (kW/m²)", "{:.3f}"), ("q_abs", "Q_abs trapecio (kW/m²)", "{:.3f}"),
        ("q_abs_exact", "Q_abs exacto (kW/m²)", "{:.3f}"), ("q_coolant", "Q_refr (kW/m²)", "{:.3f}"),
        ("balance", "Defecto de balance", "{:.1e}"),
    ], "tabla_caso_fisico")

    # 4. Figuras
    figure_verification()
    figure_convergence(rows)
    figure_diagnostics(variants)
    figure_physical()

    # Resumen en consola
    print(f"Resultados guardados en {OUT}")
    print("\nEstudio de convergencia (caso de verificación):")
    print((OUT / "tabla_convergencia.md").read_text(encoding="utf-8"))
    print("Diagnóstico de variantes:")
    print((OUT / "tabla_diagnostico.md").read_text(encoding="utf-8"))
    print("Caso físico:")
    print((OUT / "tabla_caso_fisico.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
