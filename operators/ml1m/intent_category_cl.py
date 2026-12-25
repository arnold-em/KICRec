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
    def __init__(self, graph, record_users, reliability_margin=0.1, eps=1e-12,
                 mix=1.0, category_depth=3, category_jaccard_min=0.0):
        if not isinstance(graph, Mapping):
            raise ValueError("graph must be a parsed catalog_graph mapping")
        self.profiles = category_profiles(graph, depth=category_depth)
        self.item_count = graph["item_count"]
        if isinstance(reliability_margin, bool) or not isinstance(reliability_margin, (int, float)) or not math.isfinite(reliability_margin) or not 0 <= reliability_margin <= 1:
            raise ValueError("reliability_margin must be finite and within [0,1]")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        for name, value in (("mix", mix), ("category_jaccard_min", category_jaccard_min)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(name + " must be finite and within [0,1]")
        if not isinstance(record_users, (list, tuple)) or not record_users:
            raise ValueError("record_users must be a nonempty index-ordered list/tuple")
        if any(isinstance(user, bool) or not isinstance(user, int) for user in record_users):
            raise ValueError("record_users must contain real integer user IDs")
        self.record_users = np.asarray(record_users, dtype=np.int64)
        self.reliability_margin = float(reliability_margin)
        self.eps = float(eps)
        self.mix = float(mix)
        self.category_depth = None if graph.get("category_structure") == "flat_genres" else category_depth
        self.category_jaccard_min = float(category_jaccard_min)
        tokens = sorted({token for profile in self.profiles.values() for token in profile})
        lookup = {token: index for index, token in enumerate(tokens)}
        self.category_table = np.zeros((self.item_count + 1, len(tokens)), dtype=np.bool_)
        for item, profile in self.profiles.items():
            self.category_table[item, [lookup[token] for token in profile]] = True
        self._config = {
            "version": "intent-category-original-routing-fused-loss-v3-configurable-ci",
            "intent_representation_source": "detached eval/no_grad original encode_base last observed context; CL uses fused representations",
            "category_depth_including_root": self.category_depth,
            "category_depth_requested": category_depth,
            "category_structure": graph.get("category_structure", "hierarchical_paths"),
            "catalog_items": self.item_count,
            "category_tokens": len(tokens),
            "training_records": len(record_users),
            "reliability_margin": self.reliability_margin,
            "mix": self.mix,
            "category_jaccard_min": self.category_jaccard_min,
            "category_matching": "shared last-observed-item profile token AND intersection/union >= category_jaccard_min; threshold zero still requires sharing",
            "margin_formula": "(raw_L2_d2 - raw_L2_d1) / max(raw_L2_d2, eps)",
            "eps": self.eps,
            "extra_positive_scope": "real-history anchors and real-history candidates only",
            "category_source": "last observed non-padding history item; never target or future",
            "negative_rule": "unchanged author target-ID inequality mask",
            "loss": "(1-mix)*L_original + mix*L_multi; L_multi uses mean positive log probability only on real-history rows with extras, original per-row CE otherwise",
            "no_extra_behavior": "return through original trainer info_nce and CrossEntropyLoss",
            "mix_zero_behavior": "return through original trainer info_nce and CrossEntropyLoss; eligibility may still be audited but no CI loss contribution",
            "original_positive_and_negative_masks": "unchanged original paired-view positive and target-ID negative mask",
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
                       "batches_with_extra": 0, "eligible_pairs_before_jaccard": 0,
                       "jaccard_rejected_extra_pairs": 0, "applied_extra_positive_pairs": 0,
                       "applied_anchors_with_extra": 0}

    def stats_snapshot(self):
        result = dict(self._stats)
        n = result["real_history_anchors"]
        result["reliable_fraction"] = result["reliable_anchors"] / n if n else 0.0
        result["anchors_with_extra_fraction"] = result["anchors_with_extra"] / n if n else 0.0
        result["mean_extra_positives_per_history_anchor"] = result["extra_positive_pairs"] / n if n else 0.0
        result["extra_positive_undirected_pairs"] = result["extra_positive_pairs"] // 2
        result["zero_extra_batches"] = result["batches"] - result["batches_with_extra"]
        result["pair_count_convention"] = "directed real-history anchor/candidate pairs; both directions counted"
        result["mix"] = self.mix
        result["category_depth_including_root"] = self.category_depth
        result["category_jaccard_min"] = self.category_jaccard_min
        result["category_matching_source"] = "last observed non-padding history item; never target"
        result["applied_count_note"] = "eligible extra counts when mix>0; counts do not measure gradient strength or semantic correctness"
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
        device = history_representations.device
        if device.type != "cuda" or input_seq.device != device or record_index.device != device:
            raise ValueError("GPU CI requires representations, histories and record IDs on the same CUDA device")
        if not hasattr(self, "_gpu_metadata") or self._gpu_metadata[0] != device:
            self._gpu_metadata = (device, torch.as_tensor(self.record_users, device=device),
                                  torch.as_tensor(self.category_table, device=device))
        _, record_users, category_table = self._gpu_metadata
        ids = record_index.detach().long()
        if ((ids < 0) | (ids >= len(self.record_users))).any().item():
            raise ValueError("record_index is outside the real-user mapping")
        observed = input_seq.detach().long()
        if ((observed < 0) | (observed > self.item_count)).any().item():
            raise ValueError("histories contain a reserved or invalid graph item ID")
        # Stable compaction exactly matches tuple(item for item in row if item != 0),
        # including interspersed padding and empty histories; never inspect targets.
        compact_order = torch.argsort((observed == 0).long(), dim=1, stable=True)
        canonical = observed.gather(1, compact_order)
        lengths = (observed != 0).sum(1)
        last_items = canonical.gather(1, (lengths - 1).clamp_min(0)[:, None]).flatten()
        same_history = (canonical[:, None, :] == canonical[None, :, :]).all(-1)
        query = history_representations.detach().float().contiguous()
        distances, neighbours = cluster_index.search(query, 2)
        if not isinstance(distances, torch.Tensor) or not isinstance(neighbours, torch.Tensor) or distances.device != device or neighbours.device != device:
            raise RuntimeError("FAISS nearest-two must return CUDA tensors; CPU fallback is prohibited")
        if distances.shape != (batch, 2) or neighbours.shape != (batch, 2):
            raise ValueError("nearest-two search must return [batch,2] distances and indices")
        if distances.dtype != torch.float32 or neighbours.dtype != torch.int64:
            raise ValueError("GPU FAISS nearest-two must return float32 distances and int64 indices")
        valid = (torch.isfinite(distances).all(1) & (distances[:, 0] >= 0) &
                 (distances[:, 1] >= distances[:, 0]) & (neighbours >= 0).all(1) &
                 (neighbours[:, 0] != neighbours[:, 1]))
        margin = (distances[:, 1].double() - distances[:, 0].double()) / distances[:, 1].double().clamp_min(self.eps)
        reliable = valid & (margin >= self.reliability_margin)
        category_rows = category_table[last_items]
        category_available = category_rows.any(1)
        category_overlap = category_rows[:, None, :] & category_rows[None, :, :]
        shared_category = category_overlap.any(-1)
        category_match = shared_category
        if self.category_jaccard_min > 0:
            intersection = category_overlap.sum(-1)
            category_sizes = category_rows.sum(1)
            union = category_sizes[:, None] + category_sizes[None, :] - intersection
            jaccard = intersection.double() / union.clamp_min(1).double()
            category_match = shared_category & (jaccard >= self.category_jaccard_min)
        users = record_users[ids]
        before_jaccard = (reliable[:, None] & reliable[None, :] &
                          (neighbours[:, 0, None] == neighbours[None, :, 0]) & shared_category &
                          (users[:, None] != users[None, :]) & ~same_history)
        extra = before_jaccard & category_match
        extra.fill_diagonal_(False)
        counts = extra.sum(1)
        # One small audit transfer, instead of embeddings/histories/masks round trips.
        values = torch.stack((reliable.sum(), (~valid).sum(), category_available.sum(),
                              counts.sum(), (counts > 0).sum(), counts.max(), extra.any().long(),
                              before_jaccard.sum(), (before_jaccard & ~category_match).sum())).cpu().tolist()
        self._stats["batches"] += 1
        self._stats["real_history_anchors"] += batch
        for key, value in zip(("reliable_anchors", "invalid_nearest_two_anchors", "category_available_anchors",
                               "extra_positive_pairs", "anchors_with_extra"), values[:5]):
            self._stats[key] += value
        self._stats["max_extra_positives_per_anchor"] = max(self._stats["max_extra_positives_per_anchor"], values[5])
        self._stats["batches_with_extra"] += values[6]
        self._stats["eligible_pairs_before_jaccard"] += values[7]
        self._stats["jaccard_rejected_extra_pairs"] += values[8]
        if self.mix > 0:
            self._stats["applied_extra_positive_pairs"] += values[3]
            self._stats["applied_anchors_with_extra"] += values[4]
        return extra

    @staticmethod
    def loss_with_extra(z_i, z_j, extra, negative_mask, temperature, similarity="dot", mix=1.0):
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
        if isinstance(mix, bool) or not isinstance(mix, (int, float)) or not math.isfinite(mix) or not 0 <= mix <= 1:
            raise ValueError("mix must be finite and within [0,1]")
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
        if mix == 0 or not extra.any().item():
            # Trainer also dispatches these cases directly to the author path.
            # Preserve mean CE's reduction instead of mean(unreduced CE).
            return F.cross_entropy(original_logits, labels)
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
        multi_loss = torch.where(use_multi, new_rows, original_rows).mean()
        if mix == 1:
            return multi_loss  # Preserve the old default arithmetic exactly.
        original_loss = F.cross_entropy(original_logits, labels)
        return (1 - mix) * original_loss + mix * multi_loss
