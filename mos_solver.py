import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def build_grid(L, N):
    x = np.linspace(0, L, N+2)
    dx = x[1] - x[0]
    return x, dx


def build_permittivity(x, tox, eps_ox, eps_si):
    i_ox = np.max(np.where(x <= tox))
    eps = np.zeros_like(x)
    eps[:i_ox+1] = eps_ox
    eps[i_ox+1:] = eps_si
    return eps, i_ox


def build_poisson_matrix(eps):
    N = len(eps) - 2
    diag_main = np.zeros(N+2)
    diag_up = np.zeros(N+1)
    diag_down = np.zeros(N+1)

    diag_main[0] = diag_main[-1] = 1

    for i in range(1, N+1):
        diag_main[i] = eps[i] + 0.5*(eps[i+1] + eps[i-1])
        diag_up[i] = -0.5*(eps[i] + eps[i+1])
        diag_down[i-1] = -0.5*(eps[i-1] + eps[i])

    return diags([diag_down, diag_main, diag_up], [-1, 0, 1])


def solve_poisson(
    Vg, A, dx, i_ox,
    Nd, n0, p0,
    q, k, T, phi_MS,
    max_iter=100
):
    N = A.shape[0] - 2
    V = np.zeros(N+2)

    for _ in range(max_iter):
        n = n0 * np.exp(q * V[i_ox+1:] / (k*T))
        p = p0 * np.exp(-q * V[i_ox+1:] / (k*T))

        rho = np.zeros(N+2)
        rho[i_ox+1:] = q * (Nd - n + p)

        b = rho * dx**2
        b[0] = Vg - phi_MS
        b[-1] = 0

        db = np.zeros(N+2)
        db[i_ox+1:] = -(q*q/(k*T)) * (n + p) * dx**2

        f = A @ V - b
        J = A - diags(db, 0)

        V += -spsolve(J, f)

    return V, rho
