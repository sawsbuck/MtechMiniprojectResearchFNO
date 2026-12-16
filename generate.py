"""Generate all data splits.  python generate.py [--out data] [--scale 1.0]"""
import argparse, json, os, time
import numpy as np
import solver

# name: (number of trajectories, viscosity range, seed)
SPLITS = {
    "train":        (1000, (0.010, 0.030), 1),   # fit the FNOs
    "val":          (100,  (0.010, 0.030), 2),   # model selection
    "calib":        (200,  (0.010, 0.030), 3),   # choose trigger thresholds ONLY
    "test_id":      (200,  (0.010, 0.030), 4),
    "shift_mild":   (200,  (0.007, 0.010), 5),   # unseen, lower viscosity
    "shift_strong": (200,  (0.004, 0.006), 6),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--scale", type=float, default=1.0, help="e.g. 0.05 for a quick run")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, (count, (lo, hi), seed) in SPLITS.items():
        t0 = time.time()
        count = max(2, int(round(count * args.scale)))
        rng = np.random.default_rng(seed)
        nu = np.exp(rng.uniform(np.log(lo), np.log(hi), count))   # log-uniform
        u0 = solver.initial_conditions(rng, count)
        u = np.concatenate([solver.trajectory(u0[i:i+100], nu[i:i+100])
                            for i in range(0, count, 100)])
        np.savez_compressed(f"{args.out}/{name}.npz", u=u.astype(np.float32),
                            nu=nu.astype(np.float32), t=np.arange(21) * 0.05)
        print(f"{name:13s} {u.shape}  {time.time()-t0:.0f}s", flush=True)
    json.dump({"splits": SPLITS, "n_out": solver.N_OUT, "n_fine": solver.N_FINE,
               "dt": solver.DT, "numpy": np.__version__},
              open(f"{args.out}/manifest.json", "w"), indent=2)
