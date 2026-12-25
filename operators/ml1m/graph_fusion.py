"""Two bounded, target-free graph fusion adapters; no extra encoding or objective.

SRCGATE adapts behavior-conditioned source weighting, not a reproduction of MGCN.
GUIDE adapts Q/K-side attribute fusion, not a reproduction of full TASIF.
All graph inputs are the mother's causal, already projected/scaled residuals.
"""
from contextlib import contextmanager
import copy
import weakref
import torch
from torch import nn


class GraphFusion(nn.Module):
    def __init__(self, mode, layers):
        super().__init__()
        if mode not in ('SRCGATE', 'GUIDE'):
            raise ValueError('Unknown frozen fusion mode')
        self.mode = mode
        self.layers = layers
        # Preserve every common RNG draw and original GATE initialization.
        with torch.random.fork_rng(devices=[]):
            if mode == 'SRCGATE':
                self.source_gates = nn.ModuleList([nn.Linear(192, 64) for _ in range(2)])
                for layer in self.source_gates:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
            else:
                self.source_scores = nn.ModuleList([nn.Linear(64, 1, bias=False) for _ in range(layers)])
                for layer in self.source_scores:
                    nn.init.zeros_(layer.weight)
        self._context = None
        self.reset_epoch()
        ref = weakref.ref(self)
        for name, p in self.named_parameters():
            def hook(gradient, name=name, ref=ref):
                module = ref()
                if module is not None and module.training:
                    with torch.no_grad():
                        row = module._stats['gradients'].setdefault(name, {'calls': 0, 'sum2': None})
                        value = gradient.detach().float().square().sum(dtype=torch.float64)
                        row['calls'] += 1
                        row['sum2'] = value if row['sum2'] is None else row['sum2'] + value
                return gradient
            p.register_hook(hook)

    def reset_epoch(self, epoch=None):
        self._stats = {'epoch': epoch, 'calls': 0, 'valid_token_exposures': 0,
                       'intent_nonzero_exposures': 0, 'kg_nonzero_exposures': 0,
                       'weight_sum': None, 'before_after_sum2': None, 'gradients': {}}

    @torch.no_grad()
    def _record(self, weights, di, dk, real, before, after):
        if not self.training:
            return
        row = self._stats
        row['calls'] += 1
        row['valid_token_exposures'] += int(real.sum())
        row['intent_nonzero_exposures'] += int((di.ne(0).any(-1) & real).sum())
        row['kg_nonzero_exposures'] += int((dk.ne(0).any(-1) & real).sum())
        # Vector gates average features first; GUIDE has three scalar source weights.
        values = weights.detach().float()
        if values.ndim == 4:
            values = values.mean(-1)
        value = values[real].sum(0, dtype=torch.float64)
        row['weight_sum'] = value if row['weight_sum'] is None else row['weight_sum'] + value
        value = torch.stack([before[real].detach().float().square().sum(dtype=torch.float64),
                             after[real].detach().float().square().sum(dtype=torch.float64)])
        row['before_after_sum2'] = value if row['before_after_sum2'] is None else row['before_after_sum2'] + value

    def combine(self, embeddings, base_context, di, dk, real):
        if self.mode != 'SRCGATE':
            raise RuntimeError('combine only for SRCGATE')
        z = torch.cat((base_context.detach(), di, dk), dim=-1)
        gates = torch.stack([2 * torch.sigmoid(f(z)) for f in self.source_gates], dim=-2)
        after = embeddings + gates[..., 0, :] * di + gates[..., 1, :] * dk
        result = torch.where(real.unsqueeze(-1), after, embeddings)
        self._record(gates, di, dk, real, di + dk, gates[..., 0, :] * di + gates[..., 1, :] * dk)
        return result

    @contextmanager
    def context(self, di, dk, real):
        if self.mode != 'GUIDE' or self._context is not None:
            raise RuntimeError('Invalid/nested graph fusion context')
        self._context = (di, dk, real)
        try:
            yield
        finally:
            self._context = None

    def qk_input(self, index, h):
        if self.mode != 'GUIDE' or self._context is None:
            return h
        di, dk, real = self._context
        if h.shape != di.shape or di.shape != dk.shape or real.shape != h.shape[:2]:
            raise ValueError('Graph fusion alignment mismatch')
        sources = torch.stack((h, di, dk), dim=-2)
        # Normalize per event across the three sources, NEVER across time.
        weights = torch.softmax(self.source_scores[index](sources).squeeze(-1), dim=-1)
        z = 3 * (weights.unsqueeze(-1) * sources).sum(-2)
        z = torch.where(real.unsqueeze(-1), z, h)
        self._record(weights, di, dk, real, h, z)
        return z

    def stats_snapshot(self):
        if self._context is not None:
            raise RuntimeError('Graph fusion context leaked outside encoding')
        def plain(x):
            if torch.is_tensor(x):
                return x.detach().cpu().tolist()
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items()}
            return copy.deepcopy(x)
        out = plain(self._stats)
        out.update(mode=self.mode, scope='Repeated valid-token exposures; nonzero residuals are not semantic truth or unique coverage',
                   weight_sources=['intent', 'KG'] if self.mode == 'SRCGATE' else ['current_H', 'intent', 'KG'],
                   context_clear=True)
        return out


class QKCall:
    """Non-module weak callback: parameters registered only under extension.fusion."""
    def __init__(self, extension, index):
        self.ref = weakref.ref(extension)
        self.index = index

    def __call__(self, h):
        module = self.ref()
        if module is None:
            raise RuntimeError('Fusion owner destroyed')
        return module.fusion.qk_input(self.index, h)
