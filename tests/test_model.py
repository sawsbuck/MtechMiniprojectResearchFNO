import os, sys, shutil, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import model as M
import train as T

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CFG = {"width": 32, "modes": 16, "layers": 4, "predict_increment": False,
       "lr": 1e-3, "batch_size": 64, "epochs": 2}


def test_output_shape_and_nu_dependence():
    torch.manual_seed(0)
    m = M.build(CFG)
    u = torch.randn(5, 256)
    a = m(u, torch.full((5,), 0.01)); b = m(u, torch.full((5,), 0.03))
    assert a.shape == (5, 256) and not torch.allclose(a, b)


def test_overfit_twenty_pairs():            # FR-05
    torch.manual_seed(0)
    d = np.load(f"{DATA}/train.npz")
    u, nu = torch.tensor(d["u"][:2]), torch.tensor(d["nu"][:2])
    x, v, y = T.pairs(u, nu)
    x, v, y = x[:20], v[:20], y[:20]
    m = M.build(CFG); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)    # a decaying rate is needed to reach 1e-3
    for _ in range(3000):
        loss = M.rel_l2(m(x, v), y).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    assert loss.item() < 1e-3, loss.item()


def test_ensemble_matches_members():        # FR-07
    tmp = tempfile.mkdtemp(); paths = []
    for s in range(3):
        torch.manual_seed(s); mm = M.build(CFG)
        p = f"{tmp}/m{s}.pt"; torch.save({"model": mm.state_dict(), "cfg": CFG}, p); paths.append(p)
    ens = M.Ensemble(paths)
    u, nu = torch.randn(4, 256), torch.full((4,), 0.02)
    stacked = torch.stack([m(u, nu) for m in ens.models]).detach()
    assert ens(u, nu).shape == (3, 4, 256)
    assert (ens(u, nu) - stacked).abs().max() < 1e-6
    shutil.rmtree(tmp)


def test_resume_equals_uninterrupted():     # NFR-09
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    cfg = dict(CFG, epochs=2)
    T.train(cfg, 7, DATA, a, epochs=2, frac=0.02, device="cpu")
    T.train(cfg, 7, DATA, b, epochs=1, frac=0.02, device="cpu")      # "interrupted"
    T.train(cfg, 7, DATA, b, epochs=2, frac=0.02, device="cpu")      # resumed
    sa = torch.load(f"{a}/checkpoints/fno_seed7_last.pt", weights_only=False)["model"]
    sb = torch.load(f"{b}/checkpoints/fno_seed7_last.pt", weights_only=False)["model"]
    assert all(torch.allclose(sa[k], sb[k], atol=1e-6) for k in sa)
    shutil.rmtree(a); shutil.rmtree(b)
