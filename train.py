"""Train one FNO member.   python train.py --seed 0 --config configs/fno.yaml
Resumes automatically from checkpoints/fno_seed<seed>_last.pt if it exists."""
import argparse, csv, os, time
import numpy as np
import torch
import yaml
from model import build, rel_l2, rollout


def load_split(path, device, frac=1.0):
    d = np.load(path)
    u, nu = torch.tensor(d["u"]), torch.tensor(d["nu"])
    n = max(2, int(round(len(u) * frac)))
    return u[:n].to(device), nu[:n].to(device)


def pairs(u, nu):
    """(cases, 21, N) -> inputs, viscosities, targets for every consecutive snapshot pair."""
    x, y = u[:, :-1], u[:, 1:]
    return (x.reshape(-1, u.shape[-1]), nu.repeat_interleave(x.shape[1]), y.reshape(-1, u.shape[-1]))


@torch.no_grad()
def evaluate(model, u, nu):
    model.eval()
    x, v, y = pairs(u, nu)
    one_step = rel_l2(model(x, v), y).mean().item()
    final = rel_l2(rollout(model, u[:, 0], nu, u.shape[1] - 1)[:, -1], u[:, -1]).mean().item()
    return one_step, final


def train(cfg, seed, data_dir="data", out_dir=".", epochs=None, frac=1.0, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or cfg["epochs"]
    os.makedirs(f"{out_dir}/checkpoints", exist_ok=True); os.makedirs(f"{out_dir}/logs", exist_ok=True)
    best_path = f"{out_dir}/checkpoints/fno_seed{seed}.pt"
    last_path = f"{out_dir}/checkpoints/fno_seed{seed}_last.pt"
    log_path = f"{out_dir}/logs/fno_seed{seed}.csv"

    torch.manual_seed(seed)
    model = build(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    tu, tnu = load_split(f"{data_dir}/train.npz", device, frac)
    vu, vnu = load_split(f"{data_dir}/val.npz", device, 1.0)
    x, v, y = pairs(tu, tnu)

    start, best = 0, float("inf")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"], ck["best"]
        print(f"resumed at epoch {start}", flush=True)

    new_log = not os.path.exists(log_path) or start == 0
    with open(log_path, "w" if new_log else "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["epoch", "train_loss", "val_one_step", "val_final_rollout", "lr", "seconds"])
        for epoch in range(start, epochs):
            t0 = time.time(); model.train()
            g = torch.Generator().manual_seed(seed * 100003 + epoch)      # resumable shuffling
            perm = torch.randperm(len(x), generator=g).to(device)
            total = 0.0
            for i in range(0, len(x), cfg["batch_size"]):
                idx = perm[i:i + cfg["batch_size"]]
                loss = rel_l2(model(x[idx], v[idx]), y[idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(idx)
            sched.step()
            one_step, final = evaluate(model, vu, vnu)
            w.writerow([epoch + 1, total / len(x), one_step, final, opt.param_groups[0]["lr"], time.time() - t0]); f.flush()
            print(f"epoch {epoch+1:3d}  train {total/len(x):.4f}  val 1-step {one_step:.4f}  val final {final:.4f}", flush=True)
            if one_step < best:
                best = one_step
                torch.save({"model": model.state_dict(), "cfg": cfg, "seed": seed,
                            "epoch": epoch + 1, "val_one_step": one_step}, best_path)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch + 1, "best": best}, last_path)
    return best_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--config", default="configs/fno.yaml")
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--frac", type=float, default=1.0, help="fraction of training cases, for smoke tests")
    a = p.parse_args()
    train(yaml.safe_load(open(a.config)), a.seed, a.data, ".", a.epochs, a.frac)
