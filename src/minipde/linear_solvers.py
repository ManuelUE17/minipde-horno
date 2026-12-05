from dataclasses import dataclass
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

@dataclass
class SolverResult:
    x: np.ndarray
    converged: bool
    iterations: int
    residual_history: list[float]
    elapsed: float
    method: str

def _relres(A,x,b):
    r=b-A@x; d=np.linalg.norm(b)
    return float(np.linalg.norm(r)/(d if d else 1.0))

def thomas(lower,diag,upper,b):
    a=np.array(lower,float,copy=True); d=np.array(diag,float,copy=True)
    c=np.array(upper,float,copy=True); q=np.array(b,float,copy=True)
    n=d.size
    for i in range(1,n):
        m=a[i-1]/d[i-1]; d[i]-=m*c[i-1]; q[i]-=m*q[i-1]
    x=np.empty(n); x[-1]=q[-1]/d[-1]
    for i in range(n-2,-1,-1): x[i]=(q[i]-c[i]*x[i+1])/d[i]
    return x

def solve_linear_system(A,b,method='auto',tol=1e-10,maxiter=10000,x0=None):
    b=np.asarray(b,float); n=b.size
    if method=='auto': method='sparse_direct' if sparse.issparse(A) else 'dense_direct'
    t=time.perf_counter(); hist=[]
    if method=='dense_direct':
        x=np.linalg.solve(np.asarray(A),b); hist=[_relres(A,x,b)]; ok=True; it=1
    elif method=='sparse_direct':
        x=spsolve(A,b); hist=[_relres(A,x,b)]; ok=True; it=1
    elif method in {'jacobi','gauss_seidel'}:
        M=A.tocsr() if sparse.issparse(A) else np.asarray(A)
        x=np.zeros(n) if x0 is None else np.array(x0,float,copy=True)
        diag=M.diagonal() if sparse.issparse(M) else np.diag(M)
        if np.any(diag==0): raise ValueError('zero on diagonal')
        ok=False
        for k in range(1,maxiter+1):
            if method=='jacobi':
                r=b-M@x; xnew=x+r/diag
            else:
                xnew=x.copy()
                for i in range(n):
                    row=M.getrow(i).toarray().ravel() if sparse.issparse(M) else M[i]
                    xnew[i]=(b[i]-row[:i]@xnew[:i]-row[i+1:]@x[i+1:])/diag[i]
            x=xnew; hist.append(_relres(M,x,b))
            if hist[-1] <= tol: ok=True; break
        it=k
    elif method=='thomas':
        D=A.toarray() if sparse.issparse(A) else np.asarray(A)
        x=thomas(np.diag(D,-1),np.diag(D),np.diag(D,1),b)
        hist=[_relres(A,x,b)]; ok=True; it=1
    else: raise ValueError(f'unknown method: {method}')
    return SolverResult(np.asarray(x),ok,it,hist,time.perf_counter()-t,method)


# ---------------------------------------------------------------------------
# Actividad 1: sistemas tridiagonales guardados por diagonales
# ---------------------------------------------------------------------------

@dataclass
class TridiagonalSystem:
    """Sistema tridiagonal A u = b guardado por sus tres diagonales.

    lower[i] = A[i+1, i]   (subdiagonal, longitud n-1)
    diag[i]  = A[i, i]     (diagonal principal, longitud n)
    upper[i] = A[i, i+1]   (superdiagonal, longitud n-1)
    rhs[i]   = b[i]        (término independiente, longitud n)
    """
    lower: np.ndarray
    diag: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray

    def __post_init__(self):
        self.lower = np.array(self.lower, dtype=float)
        self.diag = np.array(self.diag, dtype=float)
        self.upper = np.array(self.upper, dtype=float)
        self.rhs = np.array(self.rhs, dtype=float)
        n = self.diag.size
        if self.diag.ndim != 1 or n < 2:
            raise ValueError("the main diagonal must be a 1D array with at least 2 entries")
        if self.lower.shape != (n - 1,) or self.upper.shape != (n - 1,):
            raise ValueError("lower and upper diagonals must have length n-1")
        if self.rhs.shape != (n,):
            raise ValueError("rhs must have length n")

    @property
    def size(self) -> int:
        return self.diag.size

    def to_sparse(self):
        """Matriz A en formato disperso CSR (para SciPy)."""
        return sparse.diags([self.lower, self.diag, self.upper], offsets=[-1, 0, 1], format="csr")

    def to_dense(self) -> np.ndarray:
        return self.to_sparse().toarray()

    def matvec(self, u) -> np.ndarray:
        """Producto A u sin construir la matriz."""
        u = np.asarray(u, dtype=float)
        if u.shape != (self.size,):
            raise ValueError("u must have length n")
        out = self.diag * u
        out[:-1] += self.upper * u[1:]
        out[1:] += self.lower * u[:-1]
        return out

    def residual(self, u) -> np.ndarray:
        """Residuo algebraico r = A u - b."""
        return self.matvec(u) - self.rhs


TRIDIAGONAL_METHODS = ("thomas", "scipy", "numpy")


def solve_tridiagonal(system: TridiagonalSystem, method: str = "thomas") -> np.ndarray:
    """Resuelve un TridiagonalSystem.

    method = "thomas": algoritmo de Thomas de MiniPDE (solver propio, O(n)).
    method = "scipy":  scipy.sparse.linalg.spsolve sobre la matriz dispersa.
    method = "numpy":  numpy.linalg.solve sobre la matriz densa (referencia).
    """
    for name in ("lower", "diag", "upper", "rhs"):
        if not np.all(np.isfinite(getattr(system, name))):
            raise ValueError(f"system.{name} contains non-finite values")
    if method == "thomas":
        u = thomas(system.lower, system.diag, system.upper, system.rhs)
    elif method == "scipy":
        u = spsolve(system.to_sparse().tocsc(), system.rhs)
    elif method == "numpy":
        u = np.linalg.solve(system.to_dense(), system.rhs)
    else:
        raise ValueError(f"unknown method {method!r}; use one of {TRIDIAGONAL_METHODS}")
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u)):
        raise FloatingPointError("the linear solver returned non-finite values")
    return u
