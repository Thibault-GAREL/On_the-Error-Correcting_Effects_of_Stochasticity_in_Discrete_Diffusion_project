"""Train the digit network with the gaussian noise: a pixel moves to a nearby grey level."""
import copy
import math

import torch
import torch.nn.functional as F

from experiment_diffusion import DEVICE, EXPERIMENT, ROOT, Noise, UNet, load_mnist
from tools.run_logger import RunLogger

NOISE, STEPS, WEAK_AT, BATCH, LR = "gaussian", 10_000, 400, 128, 1e-3

torch.manual_seed(0)
noise = Noise(NOISE)
x, y = load_mnist()
x_train, y_train, x_val, y_val = x[:55_000], y[:55_000], x[55_000:], y[55_000:]

model = UNet(noise.states).to(DEVICE)
ema = copy.deepcopy(model).eval().requires_grad_(False)          # smoothed weights, the ones we keep
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
warmup_cosine = lambda i: min(1, (i + 1) / 300) * (0.05 + 0.475 * (1 + math.cos(math.pi * i / STEPS)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine)


@torch.no_grad()
def val_loss():
    with torch.random.fork_rng():
        torch.manual_seed(1234)                                  # same noise at every check
        losses = [F.cross_entropy(ema(*noise.noisy(xb), yb), xb).item()
                  for xb, yb in zip(x_val.split(500), y_val.split(500))]
    return sum(losses) / len(losses)


with RunLogger(f"unet-{NOISE}", project_root=ROOT, experiment=EXPERIMENT) as run:
    run.config(dict(noise=NOISE, steps=STEPS, weak_at=WEAK_AT, batch=BATCH, lr=LR))
    for step in run.track(range(1, STEPS + 1), desc="train"):
        i = torch.randint(len(x_train), (BATCH,), device=DEVICE)
        loss = F.cross_entropy(model(*noise.noisy(x_train[i]), y_train[i]), x_train[i])   # guess the clean pixels
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(0.999, (1 + step) / (10 + step)))

        if step % 50 == 0:
            run.metric(step=step, **{"loss/train": loss.item()})
        if step == WEAK_AT:
            torch.save(ema.state_dict(), run.model_dir / "weak.pt")
        if step % 500 == 0:
            val = val_loss()
            run.metric(step=step, show=True, **{"loss/val": val})
            if run.best("loss/val", val, step):
                torch.save(ema.state_dict(), run.model_dir / "good.pt")
    run.done()
