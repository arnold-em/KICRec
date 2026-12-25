"""Next-item, diffusion, and paired contrastive terms used by the portable runner."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Denoiser(nn.Module):
    """MLP conditioned on a reference prefix and sinusoidal diffusion time."""
    def __init__(self, steps):
        super().__init__()
        self.steps = steps
        self.null = nn.Parameter(torch.randn(1, 64))
        self.time = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.head = nn.Linear(192, 64)
        angles = torch.arange(steps)[:, None] * torch.exp(
            -math.log(10000) * torch.arange(32) / 31)
        self.register_buffer("time_table", torch.cat([angles.sin(), angles.cos()], dim=1))
        x = torch.linspace(1, 2 * steps + 1, steps)
        alpha = torch.exp(-.1 / steps - 4.95 * x / steps**2)
        keep = alpha.cumprod(0)
        prev = F.pad(keep[:-1], (1, 0), value=1.)
        scale = (1 - alpha) / (1 - keep)
        self.register_buffer("retention", keep)
        self.register_buffer("x0_factor", prev.sqrt() * scale)
        self.register_buffer("xt_factor", alpha.sqrt() * (1 - prev) / (1 - keep))
        self.register_buffer("noise_scale", ((1 - prev) * scale).sqrt())

    def forward(self, noisy, cond, steps):
        return self.head(torch.cat([noisy, cond, self.time(self.time_table[steps])], dim=1))

    def loss(self, target, reference):
        n = len(target)
        t = torch.randint(self.steps, (n,), device=target.device)
        signal = self.retention[t, None]
        noisy = signal.sqrt() * target + (1 - signal).sqrt() * torch.randn_like(target)
        drop = torch.rand(n, 1, device=target.device) < .1
        return F.mse_loss(self(noisy, torch.where(drop, self.null, reference), t), target)

    @torch.no_grad()
    def view(self, reference, guidance=2.):
        x = torch.randn_like(reference)
        for step in reversed(range(self.steps)):
            t = torch.full((len(x),), step, dtype=torch.long, device=x.device)
            positive = self(x, reference, t)
            unconditional = self(x, self.null.expand_as(reference), t)
            estimate = positive + guidance * (positive - unconditional)
            x = self.x0_factor[step] * estimate + self.xt_factor[step] * x
            if step:
                x = x + self.noise_scale[step] * torch.randn_like(x)
        return x


@torch.no_grad()
def extra_pairs(domain, histories, users, prefix, graph, categories):
    """Extra positives use observed prefixes, never their next-item labels."""
    d, k = torch.cdist(prefix, graph.raw_centroids).square().topk(2, largest=False)
    confident = (d[:, 1] - d[:, 0]) >= .1 * d[:, 1].clamp_min(1.e-12)
    # Equality of full padded sequences distinguishes repeated records.
    same_history = (histories[:, None, :] == histories[None, :, :]).all(-1)
    candidates = ((k[:, 0, None] == k[:, 0]) & confident[:, None] & confident
                  & (users[:, None] != users) & ~same_history)
    labels = categories[histories[:, -1]]
    shared = labels @ labels.T
    if domain == "ml1m":
        sizes = labels.sum(dim=1)
        union = sizes[:, None] + sizes - shared
        candidates &= shared >= .5 * union
    return candidates & (shared > 0)


def contrastive(view, observed, targets, extra=None, domain=None):
    target = targets.repeat(2)
    negatives = target[:, None] != target
    if extra is not None:
        from intent_category_cl import IntentCategoryCL
        opts = {"mix": .5} if domain == "ml1m" else {}
        return IntentCategoryCL.loss_with_extra(view, observed, extra, negatives, 1., **opts)
    z = torch.cat((view, observed))
    logits = z @ z.T
    pair = torch.arange(len(z), device=z.device).roll(len(view))
    positives = logits.gather(1, pair[:, None])
    denom = torch.cat((positives, logits.masked_fill(~negatives, -torch.inf)), dim=1)
    return (denom.logsumexp(dim=1) - positives[:, 0]).mean()


def losses(model, denoiser, users, ids, targets, reference, categories=None):
    pred_cond = model(reference)[0]
    diff = denoiser.loss(model.items(targets), pred_cond)
    with torch.no_grad():
        view = denoiser.view(model(reference)[0])
    observed, _, prefix = model(ids)
    rec = F.cross_entropy(model.logits(observed), targets)
    extra = None
    if categories is not None:
        extra = extra_pairs(model.domain, ids, users, prefix[:, -1], model.graph, categories)
    cl = contrastive(view, observed, targets, extra, model.domain)
    cfg = model.recipe
    total = rec + cfg.diff_weight * diff + cfg.cl_weight * cl
    return total, torch.stack((rec, diff, cl, total)).detach()
