"""Conditional DDPM for A -> B virtual staining (pixel space).

Condition enters by channel concatenation (Palette style): the network sees
[x_t ; A] as 6 channels and predicts the noise added at step t.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- model
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.temb = nn.Linear(tdim, cout * 2)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.temb(temb)[:, :, None, None].chunk(2, dim=1)
        h = F.silu(self.norm2(h) * (1 + scale) + shift)
        h = self.drop(h)
        return self.conv2(h) + self.skip(x)


class TimeUNet(nn.Module):
    """4-level U-Net with time conditioning; input 6ch = [x_t ; condition]."""

    def __init__(self, in_nc=6, out_nc=3, base=64, tdim=256, dropout=0.1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(tdim), nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))

        self.in_conv = nn.Conv2d(in_nc, c[0], 3, 1, 1)
        self.down = nn.ModuleList()
        ch = c[0]
        for i in range(4):
            self.down.append(nn.ModuleList([
                ResBlock(ch, c[i], tdim, dropout=dropout),
                ResBlock(c[i], c[i], tdim, dropout=dropout),
                nn.Conv2d(c[i], c[i], 4, 2, 1) if i < 3 else nn.Identity(),
            ]))
            ch = c[i]

        self.mid = ResBlock(ch, ch, tdim, dropout=dropout)

        self.up = nn.ModuleList()
        for i in reversed(range(4)):
            self.up.append(nn.ModuleList([
                nn.ConvTranspose2d(ch, c[i], 4, 2, 1) if i < 3 else nn.Identity(),
                ResBlock(c[i] * 2, c[i], tdim, dropout=dropout),
            ]))
            ch = c[i]

        self.out = nn.Sequential(
            nn.GroupNorm(8, c[0]), nn.SiLU(), nn.Conv2d(c[0], out_nc, 3, 1, 1))
        nn.init.zeros_(self.out[2].weight)
        nn.init.zeros_(self.out[2].bias)

    def forward(self, x, cond, t):
        h = self.in_conv(torch.cat([x, cond], dim=1))
        temb = self.time_mlp(t)
        skips = []
        for blocks, blk2, down in self.down:
            h = blk2(blocks(h, temb), temb)
            skips.append(h)
            h = down(h)
        h = self.mid(h, temb)
        for (up, blk) in self.up:
            h = up(h)
            s = skips.pop()
            h = blk(torch.cat([h, s], dim=1), temb)
        return self.out(h)


# ------------------------------------------------------------------ scheduler
class Diffusion:
    """DDPM with a linear or cosine beta schedule, DDIM sampling.

    Cosine (Nichol & Dhariwal 2021) spends more steps in the high-noise regime,
    which is exactly where the linear schedule leaves global structure unlearned.
    """

    def __init__(self, T=1000, beta_start=1e-4, beta_end=2e-2, schedule="linear",
                 device="cuda"):
        self.T = T
        self.device = device
        if schedule == "cosine":
            s = 0.008
            x = torch.linspace(0, T, T + 1, dtype=torch.float64)
            f = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
            f = f / f[0]
            betas = (1 - f[1:] / f[:-1]).clamp(1e-4, 0.999)
            abar = torch.cumprod(1.0 - betas, dim=0)
        else:
            betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
            abar = torch.cumprod(1.0 - betas, dim=0)
        self.abar = abar.float().to(device)
        self.betas = betas.float().to(device)

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.no_grad()
    def ddim(self, model, cond, steps=50, eta=0.0, t_start=None, x_init=None,
             guidance=1.0, progress=None):
        """DDIM sampling. cond: (B,3,H,W) in [-1,1].

        guidance > 1 uses classifier-free guidance: the difference between the
        conditional and the unconditional prediction is amplified, which forces the
        model to actually follow the input instead of falling back on its prior.
        """
        b, _, h, w = cond.shape
        x = x_init if x_init is not None else torch.randn_like(cond)
        hi = self.T - 1 if t_start is None else int(t_start)
        ts = torch.linspace(hi, 0, steps, dtype=torch.long, device=self.device)
        null = torch.zeros_like(cond) if guidance != 1.0 else None
        for i, t in enumerate(ts):
            tb = torch.full((b,), int(t), device=self.device, dtype=torch.long)
            eps = model(x, cond, tb)
            if null is not None:
                eps_u = model(x, null, tb)
                eps = eps_u + guidance * (eps - eps_u)
            a = self.abar[tb][:, None, None, None]
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            nxt = int(ts[i + 1]) if i + 1 < len(ts) else -1
            if nxt >= 0:
                an = self.abar[torch.full((b,), nxt, device=self.device, dtype=torch.long)][:, None, None, None]
                sigma = eta * ((1 - an) / (1 - a)).sqrt() * (1 - a / an).sqrt()
                noise = torch.randn_like(x) * sigma if eta > 0 else 0.0
                x = an.sqrt() * x0 + (1 - an).sqrt() * eps + noise
            else:
                x = x0
            if progress is not None:
                progress(i + 1, steps)
        return x.clamp(-1, 1)


# ------------------------------------------------------------------------ ema
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)
