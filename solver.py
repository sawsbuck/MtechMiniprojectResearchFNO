"""1D viscous Burgers, periodic on [0,1):  u_t + (u^2/2)_x = nu * u_xx
Fourier pseudo-spectral in space, ETDRK4 in time (Kassam & Trefethen, 2005)."""
from functools import lru_cache
import numpy as np

N_OUT = 256     # grid seen by the neural operator
N_FINE = 1024   # internal solver grid
DT = 5e-4       # internal time step


def resample(u, n):
    """Fourier interpolation/truncation along the last axis."""
    m = u.shape[-1]
    if m == n:
        return u
    uh = np.fft.rfft(u)
    out = np.zeros(u.shape[:-1] + (n // 2 + 1,), complex)
    k = min(m, n) // 2          # Nyquist mode of the smaller grid is dropped
    out[..., :k] = uh[..., :k]
    return np.fft.irfft(out, n) * (n / m)


def _coefficients_uncached(nu, n, dt):
    k = 2 * np.pi * np.arange(n // 2 + 1)
    L = -nu[:, None] * k**2                       # (batch, modes)
    r = np.exp(1j * np.pi * (np.arange(1, 33) - 0.5) / 32)
    z = dt * L[..., None] + r                     # contour points
    ez, ez2 = np.exp(z), np.exp(z / 2)
    mean = lambda a: dt * a.mean(-1).real
    return (k, np.exp(dt * L), np.exp(dt * L / 2),
            mean((ez2 - 1) / z),
            mean((-4 - z + ez * (4 - 3 * z + z**2)) / z**3),
            mean((2 + z + ez * (z - 2)) / z**3),
            mean((-4 - 3 * z - z**2 + ez * (4 - z)) / z**3))


@lru_cache(maxsize=4096)
def _coefficients_one(nu, n, dt):
    k, *rest = _coefficients_uncached(np.array([nu]), n, dt)
    return (k, *(a[0] for a in rest))


def _coefficients(nu, n, dt):
    """ETDRK4 coefficients, computed once per (viscosity, grid, step) and reused."""
    rows = [_coefficients_one(float(v), n, dt) for v in nu]
    return (rows[0][0], *(np.stack([r[i] for r in rows]) for i in range(1, 7)))


def advance(u, nu, T, n_fine=N_FINE, dt=DT):
    """Advance states u (batch, n) by time T; returns the same grid as the input.
    This is also the call used for solver correction."""
    u = np.atleast_2d(u).astype(float)
    nu = np.broadcast_to(np.asarray(nu, float), (u.shape[0],))
    steps = max(1, int(np.ceil(T / dt - 1e-9)))
    k, E, E2, Q, f1, f2, f3 = _coefficients(nu, n_fine, T / steps)
    keep = np.arange(n_fine // 2 + 1) < n_fine // 3          # 2/3 dealiasing
    g = -0.5j * k * keep
    N = lambda vh: g * np.fft.rfft(np.fft.irfft(vh, n_fine) ** 2)
    v = np.fft.rfft(resample(u, n_fine))
    for _ in range(steps):
        Nv = N(v)
        a = E2 * v + Q * Nv
        Na = N(a)
        b = E2 * v + Q * Na
        Nb = N(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        v = E * v + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * N(c)
    out = np.fft.irfft(v, n_fine)
    if not np.isfinite(out).all():
        raise FloatingPointError("solver blew up; reduce dt")
    return resample(out, u.shape[-1])


def trajectory(u0, nu, n_snap=20, dt_snap=0.05, n_out=N_OUT, n_fine=N_FINE, dt=DT):
    """u0 on the fine grid (batch, n_fine) -> (batch, n_snap+1, n_out).
    The state is kept on the fine grid between snapshots."""
    state, snaps = u0, [u0]
    for _ in range(n_snap):
        state = advance(state, nu, dt_snap, n_fine, dt)
        snaps.append(state)
    return np.stack([resample(s, n_out) for s in snaps], axis=1)


def initial_conditions(rng, count, n=N_FINE, modes=8, decay=1.5, amp=(0.5, 1.0)):
    """Random zero-mean Fourier series, rescaled to a random peak amplitude."""
    x = np.arange(n) / n
    k = np.arange(1, modes + 1)
    a, b = rng.standard_normal((2, count, modes)) / k**decay
    u = a @ np.sin(2 * np.pi * np.outer(k, x)) + b @ np.cos(2 * np.pi * np.outer(k, x))
    return u / np.abs(u).max(1, keepdims=True) * rng.uniform(*amp, (count, 1))
