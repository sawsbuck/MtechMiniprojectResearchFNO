"""Shared pieces for the experiment scripts: data, context, policy factory, tuning searches, frozen-policy file."""
import hashlib, json, time
import numpy as np
import controller as C, policies as P, signals as S

TEST_SPLITS = ("test_id", "shift_mild", "shift_strong")
SIGNAL_OF = {"residual": "residual", "r2": "residual_r2", "r3": "residual_excess", "disagreement": "disagreement", "steepness": "steepness"}
KINDS = ("fixed", "early", "residual", "r2", "disagreement", "steepness", "combined", "anchor")   # r3 exists but was dropped after calib signal-quality
COMBINED_SIGNALS = ("residual", "disagreement")   # chosen from CALIB signal-quality only: R2 and R3 rank bad steps backwards pooled, R1 is the best residual variant


class Data:
    def __init__(self, u, nu, name=""):
        self.u, self.nu, self.name = u, nu, name


def load_split(name, data_dir="data", max_cases=None):
    d = np.load(f"{data_dir}/{name}.npz")
    u, nu = d["u"].astype(float), d["nu"].astype(float)
    if max_cases:
        u, nu = u[:max_cases], nu[:max_cases]
    return Data(u, nu, name)


class Ctx:
    """Everything a rollout needs besides the policy."""
    def __init__(self, surrogate, ensemble=None, floor=None, steps=20, dt=S.DT, solver=None):
        self.surrogate, self.ensemble, self.floor = surrogate, ensemble, floor
        self.steps, self.dt, self.solver = steps, dt, solver

    def with_floor(self, floor):
        return Ctx(self.surrogate, self.ensemble, floor, self.steps, self.dt, self.solver)


def make_floor(data, n_grid=6, n_cases=8, seed=0, steps=20):
    return S.FloorModel.estimate(data.nu.min(), data.nu.max(), n_grid, n_cases, steps, seed=seed)


def run(ctx, data, policy, extra=(), label=False):
    return C.rollout(data.u[:, 0], data.nu, policy, ctx.surrogate, solver=ctx.solver, ensemble=ctx.ensemble,
                     reference=data.u, steps=ctx.steps, dt=ctx.dt, extra_signals=extra,
                     label_local_error=label, floor=ctx.floor)


def make_policy(kind, param, calib_q=None, block=1, anchor_a=0.5):
    if kind == "fixed": return P.FixedInterval(int(param))
    if kind == "early": return P.EarlySolver(int(param))
    if kind in SIGNAL_OF: return P.Threshold(SIGNAL_OF[kind], float(param), block=block)
    if kind == "combined": return P.Combined(COMBINED_SIGNALS, calib_q, float(param), block=block)
    if kind == "anchor": return P.AnchorStyle(a=anchor_a, gamma=float(param), block=block)
    raise ValueError(kind)


def quantile_table(x, n=201):
    x = np.asarray(x, float).ravel()
    return np.quantile(x[np.isfinite(x)], np.linspace(0, 1, n))


def open_loop(ctx, data):
    """Surrogate-only rollout carrying every signal the policies can read."""
    return run(ctx, data, P.SurrogateOnly(), extra=("residual", "residual_r2", "residual_excess", "residual_anchor", "disagreement", "steepness"))


def _is_log(kind): return kind in SIGNAL_OF


def bracket(kind, base, target=None):
    """Search bracket (cheap_end, heavy_end style bounds) for the knob of a policy kind.
    With target=None the bracket spans the whole signal range (used for freezing); otherwise it is
    narrowed around the open-loop firing rate (used for budget matching)."""
    if kind in ("fixed", "early"): return None, None
    if kind == "anchor": return 0.0, 30.0
    if kind == "combined": return 0.2, 0.9995
    s = base["signals"][SIGNAL_OF[kind]].ravel()
    s = s[np.isfinite(s)]
    if target is None:
        pos = s[s > 0]
        return max(float(pos.min()) if pos.size else 1e-12, 1e-12), float(s.max()) * 1.01
    lo = float(np.quantile(s, max(0.0, 1 - min(1.0, 2.5 * target))))
    hi = float(np.quantile(s, 1 - target / 2.5))
    return max(lo, 1e-12), max(hi, lo * 1.0001)


def match_fraction(ctx, data, kind, target, calib_q, br, iters=5, **kw):
    """Bisect the knob so the closed-loop solver fraction is close to `target`. Label-free: only fractions are used."""
    lo, hi = br
    best = None
    for _ in range(iters):
        mid = np.sqrt(lo * hi) if _is_log(kind) else 0.5 * (lo + hi)
        out = run(ctx, data, make_policy(kind, mid, calib_q, **kw))
        f = float(out["solver_fraction"].mean())
        if best is None or abs(f - target) < abs(best[1] - target):
            best = (float(mid), f, out)
        too_many = f > target
        if kind == "anchor":                        # larger gamma -> more solver calls
            hi, lo = (mid, lo) if too_many else (hi, mid)
        else:                                       # larger threshold -> fewer solver calls
            lo, hi = (mid, hi) if too_many else (lo, mid)
    return best


def tune_for_target(ctx, data, kind, eps, calib_q, br, iters=8, q=0.9, **kw):
    """Cheapest setting whose q-quantile of final-time error over `data` is <= eps.
    Returns (param, out, feasible). Uses errors on `data` (calibration split only)."""
    ok = lambda out: float(np.quantile(out["error"][:, -1], q)) <= eps
    if kind == "fixed":
        for k in range(ctx.steps, 0, -1):
            out = run(ctx, data, make_policy("fixed", k))
            if ok(out): return k, out, True
        return 1, out, False
    if kind == "early":
        for m in range(0, ctx.steps + 1):
            out = run(ctx, data, make_policy("early", m))
            if ok(out): return m, out, True
        return ctx.steps, out, False
    lo, hi = br
    heavy, cheap = (hi, lo) if kind == "anchor" else (lo, hi)      # heavy = most solver calls
    best_param, best_out = None, None
    for _ in range(iters):
        mid = np.sqrt(heavy * cheap) if _is_log(kind) else 0.5 * (heavy + cheap)
        out = run(ctx, data, make_policy(kind, mid, calib_q, **kw))
        if ok(out): best_param, best_out, heavy = float(mid), out, mid        # passes -> try cheaper
        else: cheap = mid
    if best_param is None:                                                     # never passed: report the heavy end
        out = run(ctx, data, make_policy(kind, heavy, calib_q, **kw))
        return float(heavy), out, ok(out)
    return best_param, best_out, True


# ---- frozen policy file -------------------------------------------------------------------------------------------
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def body_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def save_frozen(path, body):
    body = dict(body, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(dict(body, hash=body_hash(body)), open(path, "w"), indent=1)


def load_frozen(path, data_dir="data", ckpt_paths=(), primary=None):
    """Load and verify a frozen policy. Raises SystemExit on any mismatch (FR-04)."""
    import os
    if not os.path.exists(path):
        raise SystemExit(f"refusing to evaluate: no frozen policy at {path}")
    fz = json.load(open(path))
    h = fz.pop("hash", None)
    if h != body_hash(fz):
        raise SystemExit("refusing to evaluate: the frozen policy file was modified after freezing")
    frozen_for = str(fz.get("primary", "0"))        # files written before this field existed used member 0
    if primary is not None and frozen_for != str(primary):
        raise SystemExit(f"refusing to evaluate: policy was frozen for primary={frozen_for}, not primary={primary}")
    calib = f"{data_dir}/calib.npz"
    if os.path.exists(calib) and fz.get("calib_sha256") and file_sha256(calib) != fz["calib_sha256"]:
        raise SystemExit("refusing to evaluate: calib.npz differs from the one used for freezing")
    for p in ckpt_paths:
        want = fz.get("ckpt_sha256", {}).get(os.path.basename(p))
        if want and file_sha256(p) != want:
            raise SystemExit(f"refusing to evaluate: checkpoint {p} differs from the one used for freezing")
    return fz


def assert_no_overlap(data_dir="data"):
    """FR-21: no initial condition appears in two splits (calib/test leakage)."""
    seen = {}
    for name in ("train", "val", "calib") + TEST_SPLITS:
        u0 = np.load(f"{data_dir}/{name}.npz")["u"][:, 0]
        for row in u0:
            key = hashlib.md5(np.round(row, 10).tobytes()).hexdigest()
            if key in seen and seen[key] != name:
                raise AssertionError(f"initial condition shared by splits {seen[key]} and {name}")
            seen[key] = name
    return True
