"""Triggers. decide(step, t, signals, idx) -> bool array for the cases in idx (cases not in a solver block).
Nothing here reads true errors, except Threshold('local_error'), which is the offline oracle."""
import numpy as np


class Policy:
    block = 1            # solver steps taken once a trigger fires
    needs = ()           # signals the policy reads

    def reset(self, batch, u0): pass
    def after_solver(self, mask): pass
    def decide(self, step, t, signals, idx): raise NotImplementedError


class SurrogateOnly(Policy):
    def decide(self, step, t, signals, idx): return np.zeros(len(idx), bool)


class SolverOnly(Policy):
    def decide(self, step, t, signals, idx): return np.ones(len(idx), bool)


class FixedInterval(Policy):
    """Fires at steps k-1, 2k-1, ... (0-based), so k = 2 gives 10 solver steps in 20."""
    def __init__(self, k): self.k = k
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
    """Re-implementation from the paper's description (not the authors' code).
    eta_n = a * r_n + (1 - a) * eta_(n-1) on the solution-normalised residual; fire when eta exceeds
    u0max * exp(-gamma t) * exp(-u0max), t in physical time. Assumptions: t is physical time, the average
    restarts from 0 when control returns from the solver, and it is not updated during a solver block."""
    needs = ("residual_anchor",)

    def __init__(self, a, gamma, block=10): self.a, self.gamma, self.block = a, gamma, block

    def reset(self, batch, u0):
        self.eta = np.zeros(batch)
        self.u0max = np.abs(u0).max(1)

    def after_solver(self, mask): self.eta[mask] = 0.0

    def decide(self, step, t, signals, idx):
        self.eta[idx] = self.a * signals["residual_anchor"] + (1 - self.a) * self.eta[idx]
        thr = self.u0max[idx] * np.exp(-self.gamma * t) * np.exp(-self.u0max[idx])
        return self.eta[idx] > thr


class EarlySolver(Policy):
    """Static schedule: solver for the first m steps, surrogate afterwards. Free baseline: errors are
    largest early (fast initial transient), so this is the schedule an adaptive trigger has to beat."""
    def __init__(self, m): self.m = m
    def decide(self, step, t, signals, idx): return np.full(len(idx), step < self.m)
