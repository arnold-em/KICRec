"""Intent/category extra positives on InDiRec's real-history CL half only.

No model parameters, forward passes or random operations are added. Positive
eligibility reads detached ORIGINAL eval-mode base history representations, observed histories,
and record-index -> real-user metadata; it does not read target IDs/categories.
The author's target-ID negative mask is supplied separately to the loss.
"""

import hashlib
import json
import math
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F

from kg_sampler import category_profiles


class IntentCategoryCL:
    def __init__(self, graph, record_users, reliability_margin=0.1, eps=1e-12):
        if not isinstance(graph, Mapping):
            raise ValueError("graph must be a parsed catalog_graph mapping")
        self.profiles = category_profiles(graph)
        self.item_count = graph["item_count"]
        if isinstance(reliability_margin, bool) or not isinstance(reliability_margin, (int, float)) or not math.isfinite(reliability_margin) or not 0 <= reliability_margin <= 1:
            raise ValueError("reliability_margin must be finite and within [0,1]")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not isinstance(record_users, (list, tuple)) or not record_users:
            raise ValueError("record_users must be a nonempty index-ordered list/tuple")
        if any(isinstance(user, bool) or not isinstance(user, int) for user in record_users):
            raise ValueError("record_users must contain real integer user IDs")
        self.record_users = np.asarray(record_users, dtype=np.int64)
        self.reliability_margin = float(reliability_margin)
        self.eps = float(eps)
        tokens = sorted({token for profile in self.profiles.values() for token in profile})
        lookup = {token: index for index, token in enumerate(tokens)}
        self.category_table = np.zeros((self.item_count + 1, len(tokens)), dtype=np.bool_)
        for item, profile in self.profiles.items():
            self.category_table[item, [lookup[token] for token in profile]] = True
        self._config = {
            "version": "intent-category-original-routing-fused-loss-v2",
            "intent_representation_source": "detached eval/no_grad original encode_base last observed context; CL uses fused representations",
            "category_depth_including_root": 3,
            "catalog_items": self.item_count,
            "category_tokens": len(tokens),
            "training_records": len(record_users),
            "reliability_margin": self.reliability_margin,
            "margin_formula": "(raw_L2_d2 - raw_L2_d1) / max(raw_L2_d2, eps)",
            "eps": self.eps,
            "extra_positive_scope": "real-history anchors and real-history candidates only",
            "category_source": "last observed non-padding history item; never target or future",
            "negative_rule": "unchanged author target-ID inequality mask",
            "loss": "mean positive log probability only on real-history rows with extras; original per-row CE otherwise",
            "no_extra_behavior": "return through original trainer info_nce and CrossEntropyLoss",
            "added_trainable_parameters": 0,
            "profile_sha256": self._hash([[i, list(self.profiles[i])] for i in sorted(self.profiles)]),
            "record_users_sha256": self._hash(record_users),
        }
        self.reset_stats()

    @staticmethod
    def _hash(value):
        data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    @property
    def config(self):
        return dict(self._config)

    def reset_stats(self, epoch=None):
        self._stats = {"epoch": epoch, "batches": 0, "real_history_anchors": 0,
                       "reliable_anchors": 0, "invalid_nearest_two_anchors": 0,
                       "category_available_anchors": 0, "extra_positive_pairs": 0,
                       "anchors_with_extra": 0, "max_extra_positives_per_anchor": 0,
                       "batches_with_extra": 0}

    def stats_snapshot(self):
        result = dict(self._stats)
        n = result["real_history_anchors"]
        result["reliable_fraction"] = result["reliable_anchors"] / n if n else 0.0
        result["anchors_with_extra_fraction"] = result["anchors_with_extra"] / n if n else 0.0
        result["mean_extra_positives_per_history_anchor"] = result["extra_positive_pairs"] / n if n else 0.0
        result["extra_positive_undirected_pairs"] = result["extra_positive_pairs"] // 2
        result["zero_extra_batches"] = result["batches"] - result["batches_with_extra"]
        result["pair_count_convention"] = "directed real-history anchor/candidate pairs; both directions counted"
        return result

    def extra_positive_mask(self, history_representations, input_seq, record_index, cluster_index):
        """Return a symmetric [B,B] bool mask on the representation device.

        The nearest-two search uses the existing epoch's FAISS index and raw
        squared-L2 distances. Ties, missing neighbours and invalid distances are
        conservatively unreliable. Canonical history removes padding only.
        """
        if not isinstance(history_representations, torch.Tensor) or history_representations.ndim != 2 or not history_representations.is_floating_point():
            raise ValueError("history_representations must be floating [batch, hidden]")
        batch = history_representations.shape[0]
        if batch < 1 or not torch.isfinite(history_representations).all().item():
            raise ValueError("history representations must be nonempty and finite")
        if not isinstance(input_seq, torch.Tensor) or input_seq.ndim != 2 or input_seq.shape[0] != batch or not 1 <= input_seq.shape[1] <= 50 or input_seq.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_seq must contain integer histories of shape [batch, 1..50]")
        if not isinstance(record_index, torch.Tensor) or record_index.ndim != 1 or record_index.shape[0] != batch or record_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("record_index must be an integer [batch] index into record_users")
        ids = record_index.detach().cpu().numpy()
        if np.any((ids < 0) | (ids >= len(self.record_users))):
            raise ValueError("record_index is outside the real-user mapping")
        observed = input_seq.detach().cpu().numpy()
        if np.any((observed < 0) | (observed > self.item_count)):
            raise ValueError("histories contain a reserved or invalid graph item ID")
        histories = [tuple(int(item) for item in row if item != 0) for row in observed]
        last_items = np.asarray([history[-1] if history else 0 for history in histories], dtype=np.int64)
        # Search input is detached and contiguous; no second encoder invocation.
        query = np.ascontiguousarray(history_representations.detach().float().cpu().numpy())
        distances, neighbours = cluster_index.search(query, 2)
        distances, neighbours = np.asarray(distances), np.asarray(neighbours)
        if distances.shape != (batch, 2) or neighbours.shape != (batch, 2):
            raise ValueError("nearest-two search must return [batch,2] distances and indices")
        if not np.issubdtype(distances.dtype, np.number) or not np.issubdtype(neighbours.dtype, np.integer):
            raise ValueError("nearest-two distances must be numeric and indices integer")
        valid = (np.isfinite(distances).all(axis=1) & (distances[:, 0] >= 0) &
                 (distances[:, 1] >= distances[:, 0]) & (neighbours >= 0).all(axis=1) &
                 (neighbours[:, 0] != neighbours[:, 1]))
        margin = np.zeros(batch, dtype=np.float64)
        margin[valid] = ((distances[valid, 1].astype(np.float64) - distances[valid, 0]) /
                         np.maximum(distances[valid, 1], self.eps))
        reliable = valid & (margin >= self.reliability_margin)
        category_rows = self.category_table[last_items]
        category_available = category_rows.any(axis=1)
        shared_category = (category_rows[:, None, :] & category_rows[None, :, :]).any(axis=-1)
        users = self.record_users[ids]
        history_codes = {}
        codes = np.asarray([history_codes.setdefault(h, len(history_codes)) for h in histories])
        extra = (reliable[:, None] & reliable[None, :] &
                 (neighbours[:, 0, None] == neighbours[None, :, 0]) & shared_category &
                 (users[:, None] != users[None, :]) & (codes[:, None] != codes[None, :]))
        np.fill_diagonal(extra, False)
        counts = extra.sum(axis=1)
        self._stats["batches"] += 1
        self._stats["real_history_anchors"] += batch
        self._stats["reliable_anchors"] += int(reliable.sum())
        self._stats["invalid_nearest_two_anchors"] += int((~valid).sum())
        self._stats["category_available_anchors"] += int(category_available.sum())
        self._stats["extra_positive_pairs"] += int(counts.sum())
        self._stats["anchors_with_extra"] += int((counts > 0).sum())
        self._stats["max_extra_positives_per_anchor"] = max(self._stats["max_extra_positives_per_anchor"], int(counts.max()))
        self._stats["batches_with_extra"] += int(bool(extra.any()))
        return torch.from_numpy(extra).to(device=history_representations.device)

    @staticmethod
    def loss_with_extra(z_i, z_j, extra, negative_mask, temperature, similarity="dot"):
        """One similarity matrix; preserve original CE rows without extras.

        No in-place mutation of sim is allowed: original positives, original
        negatives and new multi-positive rows all derive from its intact values.
        Caller uses its unchanged author loss when extra contains no true entry.
        """
        if z_i.ndim != 2 or z_j.shape != z_i.shape or z_i.device != z_j.device or z_i.dtype != z_j.dtype:
            raise ValueError("CL embeddings must match [batch, hidden], device and dtype")
        batch = z_j.shape[0]
        size = 2 * batch
        if extra.shape != (batch, batch) or extra.dtype != torch.bool or extra.device != z_j.device:
            raise ValueError("extra must be a boolean [batch,batch] mask on the embedding device")
        if extra.diagonal().any().item() or not torch.equal(extra, extra.t()):
            raise ValueError("extra positives must be symmetric and exclude self")
        if negative_mask.shape != (size, size) or negative_mask.dtype != torch.bool or negative_mask.device != z_j.device:
            raise ValueError("negative_mask must be the author's boolean [2B,2B] mask")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        z = torch.cat((z_i, z_j), dim=0)
        if similarity == "dot":
            sim = torch.mm(z, z.t()) / temperature
        elif similarity == "cos":
            sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temperature
        else:
            raise ValueError("similarity must be 'dot' or 'cos'")
        positive_values = torch.cat((torch.diag(sim, batch), torch.diag(sim, -batch))).reshape(size, 1)
        original_logits = torch.cat((positive_values, sim.masked_fill(~negative_mask, -torch.inf)), dim=1)
        labels = torch.zeros(size, device=z.device, dtype=torch.long)
        original_rows = F.cross_entropy(original_logits, labels, reduction="none")
        positives = torch.zeros_like(negative_mask)
        row = torch.arange(size, device=z.device)
        positives[row, (row + batch) % size] = True
        positives[batch:, batch:] |= extra
        allowed = negative_mask | positives
        denominator = torch.logsumexp(sim.masked_fill(~allowed, -torch.inf), dim=1)
        positive_mean = sim.masked_fill(~positives, 0.0).sum(dim=1) / positives.sum(dim=1)
        new_rows = denominator - positive_mean
        use_multi = torch.cat((torch.zeros(batch, dtype=torch.bool, device=z.device), extra.any(dim=1)))
        return torch.where(use_multi, new_rows, original_rows).mean()
