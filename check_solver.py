"""Accuracy checks.  python check_solver.py"""
import numpy as np
import solver

rel = lambda a, b: np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)

def cole_hopf(u0, nu, t):
    """Exact solution for zero-mean periodic u0."""
    n = u0.size
    k = 2 * np.pi * np.fft.rfftfreq(n, 1 / n)
    uh = np.fft.rfft(u0)
    U = np.zeros_like(uh); U[1:] = uh[1:] / (1j * k[1:])      # antiderivative
    e = -np.fft.irfft(U, n) / (2 * nu)
    ph = np.fft.rfft(np.exp(e - e.max())) * np.exp(-nu * k**2 * t)
    return -2 * nu * np.fft.irfft(1j * k * ph, n) / np.fft.irfft(ph, n)

rng = np.random.default_rng(0)
u0 = solver.initial_conditions(rng, 20)

print("1) against the exact Cole-Hopf solution, nu=0.02, t=1")
num = solver.advance(u0, 0.02, 1.0)
exact = np.stack([cole_hopf(u, 0.02, 1.0) for u in u0])
print(f"   max relative L2 error: {rel(num, exact).max():.2e}")

print("2) refinement (2048 points, dt/2) at t = 0.25, 0.5, 1")
for nu in (0.01, 0.007, 0.004):
    errs = []
    for t in (0.25, 0.5, 1.0):
        a = solver.advance(u0, nu, t)
        b = solver.advance(solver.resample(u0, 2048), nu, t, 2048, solver.DT / 2)
        errs.append(rel(a, b[:, ::2]).max())
    print(f"   nu={nu}: max relative L2 " + "  ".join(f"{e:.1e}" for e in errs))

print("3) restarting from the 256-point grid (what a correction call does)")
for nu in (0.02, 0.01, 0.007, 0.004):
    tr = solver.trajectory(u0, nu)
    e = np.stack([rel(solver.advance(tr[:, i], nu, 0.05), tr[:, i + 1]) for i in range(20)], 1)
    print(f"   nu={nu}: one-interval error  median {np.median(e):.1e}  max {e.max():.1e}")

print("4) PDE residual of the TRUE solution (trapezoidal in time, spectral in space)")
def residual(u, nu, dt):
    k = 2j * np.pi * np.arange(u.shape[-1] // 2 + 1)
    uh = np.fft.rfft(u)
    rhs = np.fft.irfft(-0.5 * k * np.fft.rfft(u**2) + nu * k**2 * uh, u.shape[-1])
    r = (u[:, 1:] - u[:, :-1]) / dt - 0.5 * (rhs[:, 1:] + rhs[:, :-1])
    return np.linalg.norm(r, axis=-1) / np.linalg.norm((u[:, 1:] - u[:, :-1]) / dt, axis=-1)
for nu in (0.02, 0.01, 0.004):
    for dt in (0.05, 0.01):
        tr = solver.trajectory(u0, nu, n_snap=round(1 / dt), dt_snap=dt)
        print(f"   nu={nu}, snapshot spacing {dt}: median relative residual {np.median(residual(tr, nu, dt)):.2e}")
