"""1D Fourier neural operator for one-step Burgers prediction, plus ensemble helpers.

Input  : u(x) at time t_n, viscosity nu            ->  Output: u(x) at t_n + 0.05
Channels fed to the network: u, log(nu / NU_REF) (constant over x), x coordinate.
"""
import math
import torch
import torch.nn as nn

NU_REF = 0.015            # centre of the training viscosity range (log scale)


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x):                                   # x: (B, C, N)
        n = x.shape[-1]
        xh = torch.fft.rfft(x)
        out = torch.zeros(x.shape[0], self.weight.shape[1], n // 2 + 1,
                          dtype=torch.cfloat, device=x.device)
        k = min(self.modes, n // 2 + 1)
        out[..., :k] = torch.einsum("bik,iok->bok", xh[..., :k], self.weight[..., :k])
        return torch.fft.irfft(out, n)


class FNO1d(nn.Module):
    def __init__(self, width=32, modes=16, layers=4, predict_increment=False):
        super().__init__()
        self.predict_increment = predict_increment
        self.lift = nn.Linear(3, width)
        self.spec = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, 1)

    def forward(self, u, nu):
        """u: (B, N) states, nu: (B,) viscosities -> (B, N) next states."""
        b, n = u.shape
        x = torch.linspace(0, 1, n + 1, device=u.device, dtype=u.dtype)[:-1].expand(b, n)
        lognu = torch.log(nu / NU_REF).view(b, 1).expand(b, n)
        h = self.lift(torch.stack([u, lognu, x], -1)).transpose(1, 2)     # (B, W, N)
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            h = s(h) + w(h)
            if i < len(self.spec) - 1:
                h = torch.nn.functional.gelu(h)
        out = self.proj2(torch.nn.functional.gelu(self.proj1(h.transpose(1, 2)))).squeeze(-1)
        return u + out if self.predict_increment else out


def rel_l2(pred, target):
    """Relative L2 error per sample (B,)."""
    return torch.linalg.vector_norm(pred - target, dim=-1) / torch.linalg.vector_norm(target, dim=-1)


@torch.no_grad()
def rollout(model, u0, nu, steps=20):
    """Pure surrogate rollout: (B, N) -> (B, steps+1, N)."""
    traj = [u0]
    for _ in range(steps):
        traj.append(model(traj[-1], nu))
    return torch.stack(traj, 1)


def build(cfg):
    return FNO1d(cfg["width"], cfg["modes"], cfg["layers"], cfg.get("predict_increment", False))


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


class Ensemble:
    """M independently trained members evaluated on the same input."""

    def __init__(self, paths, device="cpu"):
        loaded = [load_checkpoint(p, device) for p in paths]
        self.models = [m for m, _ in loaded]
        self.meta = [c for _, c in loaded]

    @torch.no_grad()
    def __call__(self, u, nu):
        """-> (M, B, N): every member's prediction from the same state."""
        return torch.stack([m(u, nu) for m in self.models])
