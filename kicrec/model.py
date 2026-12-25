"""Portable KICRec encoder. The experiment-specific operators are kept byte for byte."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import sports_assets


@dataclass(frozen=True)
class Recipe:
    layers: int
    dropout: float
    clusters: int
    steps: int
    diff_weight: float
    cl_weight: float


RECIPES = {
    "beauty": Recipe(2, .5, 32, 50, 1., .2),
    "sports": Recipe(2, .5, 256, 200, 1., .4),
    "toys": Recipe(2, .5, 1024, 200, .2, .2),
    "ml1m": Recipe(3, .1, 1024, 50, 1., .2),
}


def _use_domain(name):
    """The archived operators import local siblings by their original names."""
    root = Path(__file__).resolve().parents[1] / "operators" / name
    for path in root.glob("*.py"):
        module = sys.modules.get(path.stem)
        if module is not None and Path(getattr(module, "__file__", "") or "").resolve() != path:
            raise RuntimeError(f"Conflicting import for {path.stem}. Start a new process per dataset.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


class Block(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.qkv = nn.Linear(64, 192)
        self.output = nn.Linear(64, 64)
        self.ffn = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
        self.attn_norm = nn.LayerNorm(64, eps=1e-12)
        self.ffn_norm = nn.LayerNorm(64, eps=1e-12)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, gate, index):
        b, t, _ = x.shape
        q, k, v = (y.reshape(b, t, 2, 32).transpose(1, 2)
                   for y in self.qkv(x).chunk(3, dim=-1))
        logits = q @ k.transpose(-2, -1) / (32 ** .5)
        prob = (logits + mask).softmax(dim=-1)
        context = (self.drop(prob) @ v).transpose(1, 2).reshape(b, t, 64)
        modulated = gate(index, x, context)
        x = self.attn_norm(x + self.drop(self.output(modulated)))
        return self.ffn_norm(x + self.drop(self.ffn(x)))


class SharedEncoder(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        from gated_attention import GatedAttentionExtension

        self.position = nn.Embedding(50, 64)
        self.norm = nn.LayerNorm(64, eps=1e-12)
        self.drop = nn.Dropout(recipe.dropout)
        self.blocks = nn.ModuleList(Block(recipe.dropout) for _ in range(recipe.layers))
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=.02)
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)
        self.gate = GatedAttentionExtension()

    def forward(self, ids, embeddings):
        pos = torch.arange(ids.shape[1], device=ids.device)
        causal = pos[:, None] >= pos[None, :]
        allowed = causal & (ids > 0)[:, None, None, :]
        mask = (~allowed).to(embeddings.dtype) * -10000.
        x = self.drop(self.norm(embeddings + self.position(pos)))
        for i, block in enumerate(self.blocks):
            x = block(x, mask, self.gate, i)
        return x


class KICRec(nn.Module):
    """The same encoder estimates routing states and predicts the next item.

    histories holds the complete chronological rows. All fitting functions
    reserve the last two events. Forward accepts prefixes only.
    """

    def __init__(self, domain, catalog, histories, stage="kicrec"):
        super().__init__()
        if domain not in RECIPES or stage not in ("gpe", "bir", "kicrec"):
            raise ValueError("Unknown dataset or stage")
        _use_domain(domain)
        from dual_graph import DualGraph

        self.domain, self.stage, self.recipe = domain, stage, RECIPES[domain]
        self.items = nn.Embedding(catalog["item_count"] + 2, 64, padding_idx=0)
        nn.init.normal_(self.items.weight, std=.02)
        self.encoder = SharedEncoder(self.recipe)
        opts = dict(intent_margin=.1) if domain == "ml1m" else {}
        graph = self.graph = DualGraph(catalog, self.items, **opts)
        self.scorer = None
        if domain in ("beauty", "toys"):
            from k1_edge import K1Edge
            train_items = sorted({i for row in histories for i in row[:-2]})
            graph.edge_c = K1Edge(graph, train_items)
        elif domain == "ml1m":
            from adjustable_edge import attach
            attach(graph, histories, k=1, use_knowledge=stage == "kicrec")
        else:
            from intent_top2 import attach
            attach(graph, "behavior")
            if stage == "kicrec":
                from distinct_forecast import DistinctForecast
                if self.items.num_embeddings < 14:
                    raise ValueError("Sports needs at least 12 catalog items")
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "folds.npz"
                    np.savez(path, **sports_assets(graph, histories))
                    self.scorer = DistinctForecast(path, "cpu")
                self.scorer.positive = .75

    def encode_base(self, ids):
        return self.encoder(ids, self.items(ids))

    @torch.no_grad()
    def prefix_states(self, ids):
        modes = [(module, module.training) for module in self.encoder.modules()]
        try:
            self.encoder.eval()
            return self.encode_base(ids)
        finally:
            for module, previous in modes:
                module.training = previous

    def weights(self, ids, prefix):
        """Return [batch, destination, source] history weights."""
        g = self.graph
        if self.stage == "gpe":
            pos = torch.arange(ids.size(-1), device=ids.device)
            lag = pos[:, None] - pos
            edges = ((lag >= 0) & (lag <= 5) & (ids != 0).unsqueeze(-1)
                     & (ids != 0).unsqueeze(1))
            return edges.to(prefix.dtype) / edges.sum(-1, keepdim=True).clamp_min(1)
        if self.domain == "sports":
            from intent_top2 import route
            return route(g, ids, prefix)[0]
        if self.domain == "ml1m":
            return g._intent_adjacency(ids, prefix)[0]
        if self.stage == "bir":
            from history_blend import components
            return components(g, ids, prefix, 1)[2]
        return g.intent_adjacency(ids, prefix)[0]

    def forward(self, ids):
        self.graph.validate_input_ids(ids)
        if torch.any(ids > self.graph.item_count) or torch.any(ids[:, -1] == 0):
            raise ValueError("Use left-padded histories ending in real items")
        prefix = self.prefix_states(ids)
        raw = self.items(ids)
        weights = self.weights(ids, prefix)
        message = .1 * F.linear(weights @ raw, self.graph.W_I)
        if self.domain == "ml1m":
            enhanced = self.encoder.gate.fusion.combine(
                raw, prefix, message, torch.zeros_like(message), ids != 0)
        else:
            enhanced = raw + message
        states = self.encoder(ids, enhanced)
        return states[:, -1], weights, prefix

    def logits(self, state):
        return state @ self.items.weight.T

    @torch.no_grad()
    def rank_scores(self, ids, users, *, correct=True):
        """Return candidate scores before the exclusion of consumed items."""
        if self.training:
            raise RuntimeError("Call model.eval() for ranking")
        scores = self.logits(self(ids)[0])
        if correct and self.scorer is not None:
            for key in ("labels", "membership", "forecast", "prior", "folds"):
                setattr(self.scorer, key, getattr(self.scorer, key).to(ids.device))
            scores = self.scorer.adjust(scores, ids, users)
        return scores
