"""1D Fourier neural operator for one-step Burgers prediction using neuraloperator library, plus ensemble helpers."""
import math
import torch
import torch.nn as nn
from neuralop.models import FNO

NU_REF = 0.015            # centre of the training viscosity range (log scale)

class LibFNO(nn.Module):
    def __init__(self, width=32, modes=16, layers=4, predict_increment=False):
        super().__init__()
        self.predict_increment = predict_increment
        
        # Initialize the FNO from neuraloperator
        # modes is a tuple/list for 1D FNO
        self.fno = FNO(
            n_modes=(modes,),
            in_channels=3,
            out_channels=1,
            hidden_channels=width,
            n_layers=layers,
            lifting_channel_ratio=2,
            projection_channel_ratio=2,
            positional_embedding='grid',
            use_channel_mlp=True
        )

    def forward(self, u, nu):
        """u: (B, N) states, nu: (B,) viscosities -> (B, N) next states."""
        b, n = u.shape
        x = torch.linspace(0, 1, n + 1, device=u.device, dtype=u.dtype)[:-1].expand(b, n)
        lognu = torch.log(nu / NU_REF).view(b, 1).expand(b, n)
        
        # Prepare input: (B, in_channels, N)
        # neuraloperator FNO expects input shape: (B, in_channels, N)
        inp = torch.stack([u, lognu, x], dim=1)
        
        # Forward pass through official FNO. Output shape: (B, out_channels, N)
        out = self.fno(inp).squeeze(1)
        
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
    return LibFNO(cfg["width"], cfg["modes"], cfg["layers"], cfg.get("predict_increment", False))


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"], strict=False)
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
