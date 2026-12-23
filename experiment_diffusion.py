"""Discrete diffusion on the grey levels of MNIST: three noises, one network, three ways to generate.

Notation of the paper (arXiv:2605.26582): R are the forward rates, K the forward kernel,
nu the dose of back and forth moves (nu = 0 is DPF, nu = 1 is tau-leaping).
"""
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

LEVELS = 16
ROOT = Path(__file__).resolve().parent
EXPERIMENT = "genai-discrete-diffusion"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- the three noises -----------------------------------------------------------------

class Noise:
    """'gaussian' (to a nearby grey), 'uniform' (to any grey) or 'masking' (to a mask, for good)."""

    RANGE = {"gaussian": (0.02, 150.0), "uniform": (0.003, 6.0), "masking": (0.003, 6.0)}

    def __init__(self, name, device=DEVICE):
        self.name, self.device, self.levels = name, torch.device(device), LEVELS
        self.states = LEVELS + (name == "masking")
        self.lo, self.hi = self.RANGE[name]
        R = torch.zeros(self.states, self.states, dtype=torch.float64)
        if name == "gaussian":
            i = torch.arange(LEVELS - 1)
            R[i, i + 1] = R[i + 1, i] = 1.0
        elif name == "uniform":
            R[:] = 1.0 / self.states
        else:
            R[:LEVELS, LEVELS] = 1.0
        R.fill_diagonal_(0.0)
        self.R64, self.R = R, R.float().to(self.device)
        self.cache = {}
        self.grid = torch.stack([self.kernel(self.tau(i / 999))[:LEVELS] for i in range(1000)])

    def tau(self, t):
        """Amount of noise at time t in [0, 1]."""
        return self.lo * (self.hi / self.lo) ** t

    def kernel(self, tau):
        """K[x0, x] = exp(tau Q), with only positive terms so that tiny values stay accurate."""
        if tau not in self.cache:
            out = self.R64.sum(1)
            q = float(out.max())
            P = (self.R64 + torch.diag(q - out)) / q
            s = max(0, math.ceil(math.log2(max(q * tau, 1e-12) / 0.5)))
            b = q * tau / 2**s
            term = K = torch.eye(self.states, dtype=torch.float64)
            for k in range(1, 22):
                term = term @ P * (b / k)
                K = K + term
            K = K * math.exp(-b)
            for _ in range(s):
                K = K @ K
            self.cache[tau] = (K / K.sum(1, keepdim=True)).float().to(self.device)
        return self.cache[tau]

    def add_noise(self, x, tau):
        return sample(self.kernel(tau)[x])

    def noisy(self, x0):
        """Training pairs: a random time per image, and the image noised up to that time."""
        k = torch.randint(len(self.grid), (len(x0),), device=x0.device)
        u = torch.rand(x0.shape + (1,), device=x0.device)
        xt = (u > self.grid[k[:, None, None], x0].cumsum(-1)).sum(-1).clamp(max=self.states - 1)
        return xt, k / (len(self.grid) - 1)

    def start(self, shape):
        if self.name == "masking":
            return torch.full(shape, LEVELS, device=self.device)
        return torch.randint(LEVELS, shape, device=self.device)


def sample(p):
    """One category per row of probabilities (or rates)."""
    c = p.cumsum(-1)
    u = torch.rand(c.shape[:-1] + (1,), device=p.device) * c[..., -1:]
    return (u > c).sum(-1).clamp_(max=p.shape[-1] - 1)


# --- generation: tau-leaping, DPF and DCRS ----------------------------------------------

def reverse_rates(noise, x, posterior, tau):
    """Rates back to the data, split in two: what DPF keeps, and the back and forth part."""
    K = noise.kernel(tau)[:LEVELS]
    ratio = (posterior / K.T[x].clamp_min(1e-30)) @ K          # p_t(y) / p_t(x)
    back, forth = ratio * noise.R.T[x], noise.R[x]
    return (back - forth).clamp_min(0), torch.minimum(back, forth)


@dataclass
class Restart:
    """DCRS: at time `low`, jump back to `high` with noise, then come down again."""
    low: float = 0.3
    high: float = 0.6
    share: float = 0.3      # share of the network calls spent inside the window
    churn: float = 1e-3     # tiny noise before each step of the window


@torch.no_grad()
def generate(model, noise, labels, calls, nu=0.0, restart=None):
    """One 28x28 digit per label, with exactly `calls` network calls."""
    x = noise.start((len(labels), 28, 28))

    def step(x, t, s):
        tau, dt = noise.tau(t), noise.tau(t) - noise.tau(s)
        post = model(x, torch.full((len(x),), t, device=x.device), labels).softmax(1).permute(0, 2, 3, 1)
        keep, swap = reverse_rates(noise, x, post, tau)
        rate = keep + nu * swap
        if noise.name == "gaussian":                          # ordered levels: several small moves
            up = torch.where(x < LEVELS - 1, rate.gather(-1, (x + 1).clamp(max=LEVELS - 1)[..., None])[..., 0], 0.0)
            down = torch.where(x > 0, rate.gather(-1, (x - 1).clamp(min=0)[..., None])[..., 0], 0.0)
            moves = torch.poisson((up * dt).clamp(max=1e4)) - torch.poisson((down * dt).clamp(max=1e4))
            return (x + moves.long()).clamp(0, LEVELS - 1)
        jump = torch.rand(x.shape, device=x.device) < 1 - torch.exp(-rate.sum(-1) * dt)
        return torch.where(jump, sample(rate), x)

    inside = max(1, round(restart.share * (calls - 1))) if restart else 0
    grid = torch.linspace(1, 0, calls - inside).tolist()      # the last call is the final denoising
    cut = min(range(len(grid)), key=lambda i: abs(grid[i] - restart.low)) if restart else None
    for i in range(len(grid)):
        if i > 0:
            x = step(x, grid[i - 1], grid[i])
        if i == cut:                                         # the restart, free of network calls
            x = noise.add_noise(x, noise.tau(restart.high) - noise.tau(grid[i]))
            window = torch.linspace(restart.high, grid[i], inside + 1).tolist()
            for a, b in zip(window, window[1:]):
                x = noise.add_noise(x, noise.tau(a) * restart.churn)
                x = step(x, a + math.log1p(restart.churn) / math.log(noise.hi / noise.lo), b)
    post = model(x, torch.zeros(len(x), device=x.device), labels).softmax(1).permute(0, 2, 3, 1)
    return sample(post)


# --- the network ------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, c_in, c_out, c_emb):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, 2 * c_out)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(e)[:, :, None, None].chunk(2, 1)
        return self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift)) + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm, self.att = nn.GroupNorm(8, c), nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.norm(x).flatten(2).transpose(1, 2)
        return x + self.att(z, z, z, need_weights=False)[0].transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """Noisy image, time and asked digit -> a guess of every clean pixel (logits over the grey levels)."""

    def __init__(self, states, width=48):
        super().__init__()
        w, e = width, 4 * width
        self.width = width
        self.pixel, self.digit = nn.Embedding(states, w), nn.Embedding(10, e)
        self.time = nn.Sequential(nn.Linear(w, e), nn.SiLU(), nn.Linear(e, e))
        self.inp = nn.Conv2d(w, w, 3, padding=1)
        self.d1, self.down1 = Block(w, w, e), nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.d2, self.down2 = Block(2 * w, 2 * w, e), nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1)
        self.m1, self.att, self.m2 = Block(2 * w, 2 * w, e), Attention(2 * w), Block(2 * w, 2 * w, e)
        self.u2, self.u1 = Block(4 * w, 2 * w, e), Block(3 * w, w, e)
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, LEVELS, 3, padding=1))

    def forward(self, x, t, y):
        f = torch.exp(-math.log(1e4) * torch.arange(self.width // 2, device=x.device) / (self.width // 2))
        a = 1000 * t[:, None] * f[None]
        e = F.silu(self.time(torch.cat([a.sin(), a.cos()], 1)) + self.digit(y))
        h1 = self.d1(self.inp(self.pixel(x).permute(0, 3, 1, 2)), e)
        h2 = self.d2(self.down1(h1), e)
        h = self.m2(self.att(self.m1(self.down2(h2), e)), e)
        h = self.u2(torch.cat([F.interpolate(h, scale_factor=2), h2], 1), e)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2), h1], 1), e)
        return self.out(h)


# --- data and saved weights ----------------------------------------------------------------

def load_mnist(train=True, device=DEVICE):
    """MNIST with 16 grey levels: images (N, 28, 28) as integers, and labels."""
    folder = Path("/tmp/data") if Path("/kaggle/working").is_dir() else ROOT / "data" / "1-raw"
    data = datasets.MNIST(folder, train=train, download=True)
    return (data.data.float() / 255 * (LEVELS - 1)).round().long().to(device), data.targets.to(device)


def latest(name, file):
    """Most recent saved weights, written by experiment_train_<noise>.py."""
    found = sorted((ROOT / "outputs" / "models").glob(f"{name}_run-*/{file}"))
    if not found:
        raise FileNotFoundError(f"no {file} for {name}: run the training script first")
    return found[-1]


def load_unet(noise, version="good"):
    """The network trained with this noise: 'good' (best one) or 'weak' (after 400 steps)."""
    weights = torch.load(latest(f"unet-{noise}", f"{version}.pt"), map_location=DEVICE, weights_only=True)
    net = UNet(weights["pixel.weight"].shape[0], weights["pixel.weight"].shape[1]).to(DEVICE).eval()
    net.load_state_dict(weights)
    return net
