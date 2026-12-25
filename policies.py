"""Triggers. decide(step, t, signals, idx) -> bool array for the cases in idx (cases not in a solver block).
Nothing here reads true errors, except Threshold('local_error'), which is the offline oracle."""
import numpy as np


class Policy:
    block = 1            # solver steps taken once a trigger fires
    needs = ()           # signals the policy reads

    def reset(self, batch, u0): pass
    def precommit(self, step, t, nu, idx):
        """Schedules that ignore the candidate return their solver mask here, before the surrogate runs."""
        return None
    def after_solver(self, mask): pass
    def decide(self, step, t, signals, idx): raise NotImplementedError


class SurrogateOnly(Policy):
    def decide(self, step, t, signals, idx): return np.zeros(len(idx), bool)


class SolverOnly(Policy):
    def precommit(self, step, t, nu, idx): return np.ones(len(idx), bool)
    def decide(self, step, t, signals, idx): return np.ones(len(idx), bool)


class FixedInterval(Policy):
    """Fires at steps k-1, 2k-1, ... (0-based), so k = 2 gives 10 solver steps in 20."""
    def __init__(self, k): self.k = k
    def precommit(self, step, t, nu, idx): return self.decide(step, t, None, idx)
    def decide(self, step, t, signals, idx): return np.full(len(idx), (step + 1) % self.k == 0)


class Threshold(Policy):
    def __init__(self, name, tau, block=1):
        self.name, self.tau, self.block, self.needs = name, tau, block, (name,)
    def decide(self, step, t, signals, idx): return signals[self.name] > self.tau


class Combined(Policy):
    """Mean of calibration-set percentile ranks of the named signals; fires above tau."""
    def __init__(self, names, calib_samples, tau, block=1):
        self.names, self.tau, self.block, self.needs = tuple(names), tau, block, tuple(names)
        self._sorted = {n: np.sort(np.asarray(calib_samples[n]).ravel()) for n in names}

    def score(self, signals):
        return np.mean([np.searchsorted(self._sorted[n], signals[n], side="right") / len(self._sorted[n])
                        for n in self.names], axis=0)

    def decide(self, step, t, signals, idx): return self.score(signals) > self.tau


class AnchorStyle(Policy):
    """Re-implementation of ANCHOR (arXiv 2512.19643v2) from the paper's text (not the authors' code).
    eta_n = a * r_n + (1 - a) * eta_(n-1) on the solution-normalised residual; fire when eta exceeds
    scale * u0max * exp(-gamma t) * exp(-u0max).
    Choices where the paper is silent or ambiguous: t is physical time; eta starts at 0; it is not updated
    during a solver block; reset=True restarts it from 0 when control returns from the solver.
    scale = 1 is the paper's threshold; other values are our addition, used only to reach a solver budget."""
    needs = ("residual_anchor",)

    def __init__(self, a, gamma, block=10, scale=1.0, reset=True):
        self.a, self.gamma, self.block, self.scale, self.reset_eta = a, gamma, block, scale, reset

    def reset(self, batch, u0):
        self.eta = np.zeros(batch)
        self.u0max = np.abs(u0).max(1)

    def after_solver(self, mask):
        if self.reset_eta: self.eta[mask] = 0.0

    def decide(self, step, t, signals, idx):
        r = signals["residual_anchor"]                  # a non-finite r must not poison the running average
        self.eta[idx] = np.where(np.isfinite(r), self.a * r + (1 - self.a) * self.eta[idx], self.eta[idx])
        thr = self.scale * self.u0max[idx] * np.exp(-self.gamma * t) * np.exp(-self.u0max[idx])
        return self.eta[idx] > thr


class EarlySolver(Policy):
    """Static schedule: solver for the first m steps, surrogate afterwards. Free baseline: errors are
    largest early (fast initial transient), so this is the schedule an adaptive trigger has to beat."""
    def __init__(self, m): self.m = m
    def precommit(self, step, t, nu, idx): return self.decide(step, t, None, idx)
    def decide(self, step, t, signals, idx): return np.full(len(idx), step < self.m)


class Schedule(Policy):
    """A solver mask (cases, steps) fixed before the rollout: random, viscosity-only and viscosity+time baselines."""
    def __init__(self, mask): self.mask = np.asarray(mask, bool)
    def precommit(self, step, t, nu, idx): return self.mask[idx, step]
    def decide(self, step, t, signals, idx): return self.mask[idx, step]
