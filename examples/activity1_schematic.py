"""Actividad 1 · Esquema del problema (figura para el informe).

Dibuja la placa FGM, las condiciones de contorno, k(x) y las fuentes q(x)
del caso físico y del caso de verificación. Guarda PNG y PDF en figures/.

Uso, desde la raíz del repositorio:
    python examples/activity1_schematic.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": "#b0b0b0",
                     "mathtext.fontset": "dejavusans"})

L_mm, km, kc = 10.0, 15.0, 2.0
qs, al = 3e7, 300.0          # caso físico (Beer-Lambert)
qL = 2e7                     # caso de verificación (lineal)

fig = plt.figure(figsize=(7.2, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.30, wspace=0.32,
                      left=0.09, right=0.97, top=0.97, bottom=0.10)
ax = fig.add_subplot(gs[0, :]); ax.set_axis_off()
ax.set_xlim(-5.2, 15.6); ax.set_ylim(-2.5, 3.3)

# regiones exteriores
ax.add_patch(Rectangle((-5.2, -1.0), 5.2, 2.0, color="#e3effc", lw=0))
ax.add_patch(Rectangle((10.0, -1.0), 5.6, 2.0, color="#fde3d6", lw=0))
# placa con gradiente metal -> cerámica
cmap = LinearSegmentedColormap.from_list("fgm", ["#8f99a3", "#f3ead6"])
ax.imshow(np.linspace(0, 1, 256)[None, :], extent=[0, 10, -1, 1], aspect="auto", cmap=cmap, zorder=1)
ax.add_patch(Rectangle((0, -1), 10, 2, fill=False, ec=TXT, lw=1.0, zorder=2))
ax.text(0.25, -0.78, "acero", ha="left", va="center", fontsize=8.5, color="white", zorder=3)
ax.text(9.8, -0.8, "ZrO$_2$", ha="right", va="center", fontsize=8.5, color=TXT, zorder=3)
ax.text(3.4, 0.28, "placa FGM", ha="center", va="center", fontsize=9.5, weight="bold", zorder=3)
ax.text(3.4, -0.22, "$k(x)$: 15 → 2 W/(m·K)", ha="center", va="center", fontsize=9, zorder=3)


# radiación absorbida (flechas onduladas que entran desde el gas)
for y0, xend in [(0.55, 8.3), (0.05, 7.3), (-0.42, 8.6)]:
    t = np.linspace(0, 1, 200); xs = 14.2 + (xend - 14.2)*t
    ys = y0 + 0.13*np.sin(2*np.pi*6*t)
    ax.plot(xs, ys, color=ORANGE, lw=1.3, zorder=4, alpha=0.9)
    ax.add_patch(FancyArrowPatch((xs[-6], ys[-6]), (xs[-1], ys[-1]), arrowstyle="-|>",
                                 mutation_scale=9, color=ORANGE, lw=1.3, zorder=4))
# calor hacia el refrigerante
for y0 in (0.45, -0.45):
    ax.add_patch(FancyArrowPatch((-0.3, y0), (-2.6, y0), arrowstyle="-|>", mutation_scale=11,
                                 color=BLUE, lw=1.6, zorder=4))

# etiquetas de contorno
ax.text(-2.6, 2.75, "Refrigerante", ha="center", va="center", fontsize=9, weight="bold")
ax.text(-2.6, 2.15, "Dirichlet", ha="center", va="center", fontsize=8.5, color=TXT2)
ax.text(-2.6, 1.55, "$u(0)=u_0=400$ K", ha="center", va="center", fontsize=9)
ax.text(12.8, 2.75, "Gas caliente", ha="center", va="center", fontsize=9, weight="bold")
ax.text(12.8, 2.15, "Robin", ha="center", va="center", fontsize=8.5, color=TXT2)
ax.text(12.8, 1.55, "$-k(L)\\,u'(L)=h\\,[u(L)-u_\\infty]$", ha="center", va="center", fontsize=9)
ax.text(12.8, -1.3, "$h=1000$ W/(m$^2$·K)\n$u_\\infty=1300$ K", ha="center", va="top", fontsize=8.5)
ax.text(5.0, 2.45, "$-\\dfrac{d}{dx}\\left[k(x)\\dfrac{du}{dx}\\right]=q(x),\\quad 0<x<L$",
        ha="center", va="center", fontsize=10.5)
ax.text(11.0, -1.3, "", fontsize=1)
ax.text(9.9, 1.25, "radiación de la llama, absorbida en el material", ha="right", va="center",
        fontsize=8, color=TXT2)

# eje x
ax.add_patch(FancyArrowPatch((0, -1.6), (10.5, -1.6), arrowstyle="-|>", mutation_scale=10,
                             color=TXT, lw=0.9))
for xv, lab in [(0, "$x=0$"), (10, "$x=L=10$ mm")]:
    ax.plot([xv, xv], [-1.45, -1.75], color=TXT, lw=0.9)
    ax.text(xv, -1.95, lab, ha="center", va="top", fontsize=8.5)

# paneles inferiores
x = np.linspace(0, L_mm, 300); xm = x/1000
axk = fig.add_subplot(gs[1, 0]); axq = fig.add_subplot(gs[1, 1])
for a in (axk, axq):
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.set_xlabel("$x$ (mm)"); a.set_xlim(0, L_mm)
axk.plot(x, km + (kc - km)*x/L_mm, color=TXT, lw=1.6)
axk.set_ylabel("$k(x)$  [W/(m·K)]"); axk.set_ylim(0, 16.5)
axk.set_title("Conductividad (regla de las mezclas)", fontsize=9, loc="left")
axq.plot(x, qs*np.exp(-al*(0.01 - xm))/1e6, color=ORANGE, lw=1.6,
         label="caso físico: $q_s\\,e^{-\\alpha(L-x)}$")
axq.plot(x, qL*xm/0.01/1e6, color=BLUE, lw=1.6, label="caso de verificación: lineal")
axq.set_ylabel("$q(x)$  [MW/m$^3$]"); axq.set_ylim(0, 32)
axq.set_title("Fuente de calor", fontsize=9, loc="left")
axq.legend(frameon=False, fontsize=7.5, loc="upper left")

out = Path(__file__).resolve().parent.parent / "figures"
out.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"esquema_problema.{ext}", dpi=300)
print(f"Esquema guardado en {out}")
