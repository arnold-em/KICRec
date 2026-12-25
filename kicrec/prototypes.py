"""Raw L2 intent centers and training-only retrieval pools."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .data import memberships


def semantic_seeds(graph, k, path=None):
    """Use a supplied semantic bank or derive a local one from direct categories."""
    from semantic_guidance import SemanticSeeds
    with tempfile.TemporaryDirectory() as tmp:
        if path is None:
            path = Path(tmp) / "bank.json"
            bank = dict(item_count=graph.item_count,
                        rows=memberships(graph)[:graph.item_count + 1],
                        vocabulary=list(range(graph.category_count)))
            path.write_text(json.dumps(bank), encoding="utf-8")
        settings = dict(bank_sha256=sha256(Path(path).read_bytes()).hexdigest(),
                        blend_weight=.1, maximum_seed_fraction=.25,
                        minimum_prefix_support=64, maximum_support_fraction=.5,
                        refinement_iterations=20, K=k)
        seeds = SemanticSeeds(path, settings)
        if seeds.item_count != graph.item_count:
            raise ValueError("The semantic bank and catalog differ in size")
        return seeds


def assign(x, centers, chunk=4096):
    """Compute assignments in chunks instead of materializing an N by K matrix."""
    distances, indices = [], []
    for rows in x.split(chunk):
        values, labels = torch.cdist(rows, centers).min(dim=1)
        distances.append(values.square())
        indices.append(labels)
    return torch.cat(indices), torch.cat(distances)


def refine(x, centers, iterations):
    for _ in range(iterations):
        tags, _ = assign(x, centers)
        sums = torch.zeros_like(centers).index_add_(0, tags, x)
        sizes = torch.bincount(tags, minlength=len(centers)).unsqueeze(1)
        update = torch.where(sizes > 0, sums / sizes.clamp_min(1), centers)
        if torch.equal(update, centers):
            break
        centers = update
    tags, costs = assign(x, centers)
    return centers, tags, float(costs.sum())


class ReferencePool:
    """Prefix IDs have stable order across passes, even when training is shuffled."""
    def __init__(self, model, count, *, semantic_bank=None, demo=False, seed=2022):
        self.k, self.demo = count, demo
        self.generator = torch.Generator().manual_seed(seed)
        self.random = random.Random(seed)
        self.pools = [[] for _ in range(count)]
        self.seeds = None
        if model.domain in ("beauty", "sports"):
            self.seeds = semantic_seeds(model.graph, count, semantic_bank)
        elif semantic_bank is not None:
            raise ValueError("A semantic bank is only used on Beauty and Sports")

    @torch.no_grad()
    def refresh(self, model, loader):
        """Extract dropout-free states from the unguided pass once per prefix."""
        device = model.items.weight.device
        prefix_rows, features = [], []
        for _, ids, _ in loader:
            prefix_rows.append(ids)
            features.append(model.prefix_states(ids.to(device))[:, -1].contiguous())
        self.bank = torch.cat(prefix_rows)
        x = torch.cat(features)
        if len(x) <= self.k or self.k < 2:
            raise ValueError("Need more training prefixes than centers, and at least two centers")
        best = float("inf")
        rounds = 2 if self.demo else 20
        for _ in range(1 if self.demo else 5):
            index = torch.randperm(len(x), generator=self.generator)[:self.k]
            centers, tags, cost = refine(x, x[index.to(device)], rounds)
            if cost < best:
                chosen, assignment, best = centers, tags, cost
        if not np.isfinite(best):
            raise FloatingPointError("Clustering produced no finite solution")
        if self.seeds is not None:
            init, report = self.seeds.initialize(
                x.cpu().numpy(), self.bank[:, -1].numpy(), chosen.cpu().numpy())
            if report["seeded_centroids"]:
                chosen, assignment, _ = refine(x, torch.from_numpy(init).to(device), rounds)
        model.graph.set_centroids(chosen)
        for i, tag in enumerate(assignment.tolist()):
            self.pools[tag].append(i)

    @torch.no_grad()
    def sample(self, model, ids):
        # Preserve the reference convention: one lookup by the first member,
        # then sampling with replacement for the whole batch.
        state = model.encode_base(ids)[:1, -1]
        ordered = torch.cdist(state, model.graph.raw_centroids)[0].argsort()
        pool = next(self.pools[k] for k in ordered.tolist() if self.pools[k])
        rows = self.random.choices(pool, k=len(ids))
        return self.bank[rows].to(ids.device)
