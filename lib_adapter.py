"""Build a Ctx (surrogate + ensemble callables) from trained checkpoints. Backend 'lib' = neuraloperator FNO
(model_lib.py on Colab), 'own' = my model.py. The primary predictor is one member (default 0) or the ensemble mean."""
import glob, os
import numpy as np
import controller as C
from harness import Ctx


def build_ctx(ckpt_dir="checkpoints_lib", backend="lib", primary=0, device=None, seeds=(0, 1, 2, 3, 4)):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if backend == "lib":
        from model_lib import Ensemble
    else:
        from model import Ensemble
    paths = [os.path.join(ckpt_dir, f"fno_seed{s}.pt") for s in seeds]
    ens = Ensemble(paths, device)
    ens_fn = C.torch_ensemble(ens, device)
    if primary == "mean":
        sur = lambda u, nu: ens_fn(u, nu).mean(0)
    else:
        sur = C.torch_surrogate(ens.models[int(primary)], device)
    return Ctx(sur, ens_fn), paths


def add_common_args(p):
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--primary", default="0", help="member index 0-4, or 'mean' for the ensemble mean")
    p.add_argument("--max-cases", type=int, default=None, help="use only the first N cases of each split (quick runs)")
    p.add_argument("--out", default="results")
    return p


def ctx_from_args(a):
    prim = a.primary if a.primary == "mean" else int(a.primary)
    return build_ctx(a.ckpt, a.backend, prim)
