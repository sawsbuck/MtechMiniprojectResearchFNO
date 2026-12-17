"""Reliability signals for one candidate step u0 -> u1 (spacing dt). All numpy, batch-first."""
import numpy as np

DT = 0.05
_EPS = 1e-12


def rhs(u, nu):
    """F(u) = -0.5 d/dx(u^2) + nu u_xx, spectral, periodic on a unit interval. u: (..., N)."""
    n = u.shape[-1]
    k = 2j * np.pi * np.arange(n // 2 + 1)
    nu = np.asarray(nu, float)[..., None]
    return np.fft.irfft(-0.5 * k * np.fft.rfft(u**2) + nu * k**2 * np.fft.rfft(u), n)


def residual_parts(u0, u1, nu, dt=DT):
    """Norms of: the discretised-PDE residual, the time derivative, and the new state."""
    ut = (u1 - u0) / dt
    r = ut - 0.5 * (rhs(u0, nu) + rhs(u1, nu))
    norm = lambda a: np.linalg.norm(a, axis=-1)
    return norm(r), norm(ut), norm(u1)


def residual(u0, u1, nu, dt=DT):
    """R1: residual norm divided by the norm of the time derivative (section 4.4 of the plan)."""
    nr, nut, _ = residual_parts(u0, u1, nu, dt)
    return nr / (nut + _EPS)


def residual_anchor(u0, u1, nu, dt=DT):
    """ANCHOR-style normalisation: residual norm divided by the norm of the new state."""
    nr, _, nu1 = residual_parts(u0, u1, nu, dt)
    return nr / (nu1 + _EPS)


def disagreement(preds):
    """preds: (M, B, N) predictions of M members from the same state -> (B,)."""
    mean = preds.mean(0)
    spread = np.sqrt(((preds - mean) ** 2).sum(-1).mean(0))
    return spread / (np.linalg.norm(mean, axis=-1) + _EPS)


def local_error(candidate, solver_next):
    """OFFLINE label: error of the candidate against one solver step from the same state."""
    return np.linalg.norm(candidate - solver_next, axis=-1) / (np.linalg.norm(solver_next, axis=-1) + _EPS)


def residual_floor(nu, n_cases=8, seed=0, dt=DT):
    """R2 normaliser: median R1 of EXACT solutions at viscosity nu (costs a few solver runs)."""
    import solver
    u0 = solver.initial_conditions(np.random.default_rng(seed), n_cases)
    tr = solver.trajectory(u0, nu, n_snap=int(round(1 / dt)), dt_snap=dt)
    return float(np.median(residual(tr[:, :-1], tr[:, 1:], nu, dt)))


class FloorModel:
    """R2 normaliser: median R1 of EXACT solutions as a function of (viscosity, step).
    Estimated from a few solver trajectories on a log-spaced viscosity grid covering the range being served
    (set-up cost: n_grid * n_cases solver trajectories, reported in the timing). Interpolated in log(nu), log(R1)."""

    def __init__(self, nu_grid, table):
        self.log_nu = np.log(np.asarray(nu_grid, float))
        self.log_table = np.log(np.maximum(np.asarray(table, float), _EPS))     # (G, steps)

    @classmethod
    def estimate(cls, nu_lo, nu_hi, n_grid=6, n_cases=8, steps=20, dt=DT, seed=0):
        import solver
        nu_hi = max(nu_hi, nu_lo * 1.01)
        nus = np.geomspace(nu_lo, nu_hi, n_grid)
        u0 = solver.initial_conditions(np.random.default_rng(seed), n_cases)
        rows = []
        for nu in nus:
            tr = solver.trajectory(u0, nu, n_snap=steps, dt_snap=dt)
            rows.append(np.median(residual(tr[:, :-1], tr[:, 1:], nu, dt), axis=0))
        return cls(nus, np.array(rows))

    def __call__(self, nu, step):
        x = np.log(np.asarray(nu, float))
        g = self.log_nu
        j = np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2)
        w = np.clip((x - g[j]) / (g[j + 1] - g[j]), 0.0, 1.0)
        col = self.log_table[:, min(step, self.log_table.shape[1] - 1)]
        return np.exp((1 - w) * col[j] + w * col[j + 1])


def steepness(u):
    """max |du/dx| of a state (spectral). Free baseline: needs no model and no PDE residual."""
    n = u.shape[-1]
    k = 2j * np.pi * np.arange(n // 2 + 1)
    return np.abs(np.fft.irfft(k * np.fft.rfft(u), n)).max(-1)
