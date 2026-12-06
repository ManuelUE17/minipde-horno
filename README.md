# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Actividad 1 · Difusión estacionaria con conductividad variable

Resuelve con diferencias finitas conservativas (balance de energía en cada celda) el problema

```math
-\frac{d}{dx}\left(k(x)\,\frac{du}{dx}\right)=q(x),\quad 0 \lt x \lt L,\qquad u(0)=u_0,\qquad -k(L)\,u'(L)=h\,\bigl[u(L)-u_\infty\bigr]
```

Aplicación: placa de 10 mm con gradiente funcional, de acero en la cara refrigerada (x = 0) a circona
en la cara expuesta al gas caliente (x = L), con k(x) lineal de 15 a 2 W/(m·K).

- **Versión evaluada:** etiqueta `actividad1-v1.0`.
- **Informe:** PDF entregado en el campus. Incluye el hash corto del commit etiquetado.

### Dónde está cada parte

| Parte | Archivo |
|---|---|
| Modelo, ensamblaje, resolución y balance de energía | `src/minipde/models/diffusion_stationary.py` |
| Casos de la actividad: verificación (solución manufacturada) y caso físico (Beer-Lambert) | `src/minipde/models/activity1_cases.py` |
| Conductividad en las caras (media armónica o aritmética) y filas interiores | `src/minipde/operators.py` |
| Condiciones de contorno Dirichlet y Robin (media celda, directa y de 3 puntos) | `src/minipde/boundary_conditions.py` |
| Almacenamiento tridiagonal y solver de Thomas (SciPy y NumPy como referencia) | `src/minipde/linear_solvers.py` |
| Errores L∞ y L2 y orden observado | `src/minipde/verification.py` |
| Tests de la actividad | `tests/test_diffusion_stationary.py` |
| Script único que genera todas las figuras y tablas | `examples/activity1_diffusion.py` |
| Comprobaciones simbólicas con SymPy (solución manufacturada y truncamiento) | `examples/activity1_manufactured_solution.py`, `examples/activity1_truncation_error.py` |
| Esquema del problema (lo ejecuta el script único) | `examples/activity1_schematic.py` |

### Instalación y ejecución

Requiere Python 3.10 o posterior. Todos los comandos se ejecutan desde la raíz del repositorio.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/activity1_diffusion.py
```

Si PowerShell no permite activar el entorno, se puede autorizar solo para la sesión actual con
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Linux y macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/activity1_diffusion.py
```

Dependencias (declaradas en `pyproject.toml`): NumPy, SciPy y Matplotlib. Las de desarrollo
(`.[dev]`) añaden pytest, Ruff y SymPy.

Comprobaciones simbólicas opcionales:

```powershell
python examples/activity1_manufactured_solution.py
python examples/activity1_truncation_error.py
```

### Qué genera el script

`python examples/activity1_diffusion.py` crea la carpeta `figures/` si no existe y escribe en ella
(en PNG y PDF las figuras, en CSV y Markdown las tablas). La carpeta no se versiona: todo se regenera.

| Archivo | Contenido |
|---|---|
| `esquema_problema` | Placa, condiciones de contorno, k(x) y fuentes de los dos casos |
| `verificacion_solucion` | Solución numérica frente a la exacta y error en cada nodo |
| `convergencia_loglog` | Errores L∞ y L2 frente a Δx (N = 21, 41, 81 y 161) |
| `diagnostico_variantes` | Media armónica frente a aritmética y variantes de la condición Robin |
| `caso_fisico` | Temperatura y flujo de calor del caso físico frente al de verificación |
| `tabla_convergencia` | Errores, orden observado, residuo, defecto de balance y Thomas frente a SciPy |
| `tabla_diagnostico` | Error, orden y balance de cada variante |
| `tabla_caso_fisico` | u(L), orden estimado sin solución exacta y balance de energía |

### Resultados esperados

- `pytest -q`: 41 tests superados (21 de la actividad).
- Caso de verificación: el error L∞ baja de 0,99 K (N = 21) a 0,016 K (N = 161), con orden
  observado entre 1,99 y 2,00. Residuo relativo y defecto de balance entre 10⁻¹⁵ y 10⁻¹³ (redondeo).
- Caso físico: u(L) ≈ 979,03 K con N = 321. Entran 321 kW/m² desde el gas, se absorben 95 kW/m²
  y salen 416 kW/m² hacia el refrigerante.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Ejemplos

```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py
```

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


### v0.4.1 - Ecuaciones y sistemas no lineales

Se añaden:
- `newton_scalar`: Newton escalar con amortiguación;
- `newton_system`: Newton vectorial con Jacobiano analítico o numérico y búsqueda de Armijo;
- un sistema no lineal 2x2;
- el problema `-u'' + lambda u^3 = f` con solución manufacturada;
- pruebas automáticas y monitorización de residuo, incremento y amortiguación.

Ejecute:
```powershell
python examples/nonlinear_scalar_demo.py
python examples/nonlinear_system_demo.py
python examples/nonlinear_poisson_1d.py
python -m pytest -q
```
