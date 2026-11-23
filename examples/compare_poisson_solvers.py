import numpy as np
import matplotlib.pyplot as plt
from minipde import uniform_grid, assemble_poisson_1d, solve_linear_system, max_error

def source(x): return np.pi**2*np.sin(np.pi*x)
def exact(x): return np.sin(np.pi*x)

def main():
    x=uniform_grid(0,1,161); A,b=assemble_poisson_1d(x,source,sparse=True)
    methods=['sparse_direct','thomas','jacobi','gauss_seidel']
    print(f"{'método':16s} {'iter':>7s} {'residuo':>12s} {'error':>12s} {'tiempo(s)':>12s}")
    for m in methods:
        r=solve_linear_system(A,b,method=m,tol=1e-9,maxiter=20000)
        print(f"{m:16s} {r.iterations:7d} {r.residual_history[-1]:12.3e} {max_error(r.x,exact(x)):12.3e} {r.elapsed:12.3e}")
        if len(r.residual_history)>1: plt.semilogy(r.residual_history,label=m)
    plt.xlabel('Iteración'); plt.ylabel('Residuo relativo'); plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()
if __name__=='__main__': main()


# ===================== Estudio de sensibilidad de malla =====================
def mesh_study(Ns=(41,81,161), tol=1e-9, maxiter=20000):
    methods=['sparse_direct','thomas','jacobi','gauss_seidel']; markers=['o','s','^','D']
    hs=[]; errs={m:[] for m in methods}; conv={m:[] for m in methods}
    print(f"\nESTUDIO DE MALLA\n{'método':16s} {'N':>5s} {'h':>9s} {'iter':>7s} {'residuo':>12s} {'error':>12s} {'orden p':>8s}")
    for N in Ns:
        x=uniform_grid(0,1,N); A,b=assemble_poisson_1d(x,source,sparse=True); hs.append(x[1]-x[0])
        for m in methods:
            r=solve_linear_system(A,b,method=m,tol=tol,maxiter=maxiter)
            res=r.residual_history[-1]; errs[m].append(max_error(r.x,exact(x))); conv[m].append(res<=tol)
            p=f"{np.log(errs[m][-2]/errs[m][-1])/np.log(hs[-2]/hs[-1]):8.3f}" if len(hs)>1 else f"{'-':>8s}"
            print(f"{m:16s} {N:5d} {hs[-1]:9.5f} {r.iterations:7d} {res:12.3e} {errs[m][-1]:12.3e} {p}{'' if res<=tol else '  * no converge'}")
        print()
    if not all(all(c) for c in conv.values()):
        print(f"* Residuo > tol tras maxiter={maxiter}: el error puede incluir error de iteración, no sólo de malla.")
    hs=np.array(hs); plt.figure()
    for m,mk in zip(methods,markers): plt.loglog(hs,errs[m],marker=mk,ms=7,label=m)
    plt.loglog(hs,0.4*errs['sparse_direct'][0]*(hs/hs[0])**2,'k:',label=r'$\mathcal{O}(h^2)$')
    plt.xlabel('h'); plt.ylabel(r'Error máximo $\|u_h-u\|_\infty$'); plt.grid(True,which='both',alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()
if __name__=='__main__': mesh_study()
