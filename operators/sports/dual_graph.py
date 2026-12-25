"""Prefix-local intent event graph plus a full-path category graph.

Attach after hashing original weights and before creating the optimizer. The
event graph is rebuilt from each input: no global interaction graph or permanent
item-intent label is stored. Category metadata is static/catalog transductive;
its paths imply hierarchy, but have no attribute effective-time annotations.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from kg_sampler import category_profiles


def _digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class DualGraph(nn.Module):
    def __init__(self, graph, original_item_embeddings):
        super().__init__()
        if not isinstance(graph, Mapping):
            raise ValueError("graph must be a parsed catalog_graph mapping")
        category_profiles(graph)  # Validate IDs, paths, category references, reserved rows.
        if not isinstance(original_item_embeddings, nn.Embedding):
            raise ValueError("original_item_embeddings must be an initialized nn.Embedding")
        self.item_count = graph["item_count"]
        self.item_size, self.hidden_size = original_item_embeddings.weight.shape
        if self.item_size < self.item_count + 1:
            raise ValueError("embedding table does not cover the catalog item IDs")
        if not original_item_embeddings.weight.is_floating_point():
            raise ValueError("item embeddings must be floating point")
        inverse = {value: tuple(part.strip().casefold() for part in path.split(">"))
                   for path, value in graph["category_vocabulary"].items()}
        explicit = set(inverse.values())
        nodes = set(explicit)
        hierarchy = set()
        for path in explicit:
            for depth in range(1, len(path) + 1):
                nodes.add(path[:depth])
                if depth > 1:
                    hierarchy.add((path[:depth], path[:depth-1]))
        if not nodes:
            raise ValueError("catalog must contain category paths")
        self.category_paths = tuple(sorted(nodes))
        lookup = {path: index for index, path in enumerate(self.category_paths)}
        self.category_count = len(lookup)
        directed_hierarchy = sorted((lookup[child], lookup[parent]) for child, parent in hierarchy)
        self._hierarchy_edges = directed_hierarchy
        # A_C includes both child->parent and parent->child relations plus self.
        adjacency = torch.eye(self.category_count, dtype=torch.float32)
        for child, parent in directed_hierarchy:
            adjacency[child, parent] = adjacency[parent, child] = 1.0
        degree = adjacency.sum(dim=1)
        normalized = adjacency / torch.sqrt(degree[:, None] * degree[None, :])
        p_items, p_categories, p_values = [], [], []
        explicit_members = [[] for _ in self.category_paths]
        branch_degrees = []
        raw_membership_count = 0
        for item in range(1, self.item_count + 1):
            paths = {inverse[index] for index in graph["item_categories"][item]}
            raw_membership_count += len(paths)
            for path in paths:
                explicit_members[lookup[path]].append(item)
            effective = {path for path in paths if len(path) >= 2}
            deepest = sorted(path for path in effective
                             if not any(len(other) > len(path) and other[:len(path)] == path
                                        for other in effective))
            branch_degrees.append(len(deepest))
            for path in deepest:
                p_items.append(item)
                p_categories.append(lookup[path])
                p_values.append(1.0 / len(deepest))
        p_indices = torch.tensor([p_items, p_categories], dtype=torch.long)
        p_weights = torch.tensor(p_values, dtype=torch.float32)
        if not p_values:
            p_indices = torch.empty((2, 0), dtype=torch.long)
        source_weight = original_item_embeddings.weight.detach().cpu()
        category_initial = torch.zeros((self.category_count, self.hidden_size), dtype=source_weight.dtype)
        for category, members in enumerate(explicit_members):
            if members:
                category_initial[category] = source_weight[members].mean(dim=0)
        device, dtype = original_item_embeddings.weight.device, original_item_embeddings.weight.dtype
        # Direct Parameter construction avoids nn.Linear/Embedding random init.
        self.category_embeddings = nn.Parameter(category_initial.to(device=device, dtype=dtype))
        self.W_I = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size, device=device, dtype=dtype))
        self.W_C = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size, device=device, dtype=dtype))
        self.register_buffer("category_adjacency", normalized.to(device=device, dtype=dtype))
        self.register_buffer("p_indices", p_indices.to(device=device))
        self.register_buffer("p_values", p_weights.to(device=device, dtype=dtype))
        self.register_buffer("raw_centroids", torch.empty((0, self.hidden_size), device=device, dtype=dtype))
        graph_definition = {
            "item_count": self.item_count, "item_size": self.item_size,
            "nodes": [list(path) for path in self.category_paths],
            "hierarchy_child_parent": directed_hierarchy,
            "p_items": p_items, "p_categories": p_categories, "p_weights": p_values,
            "initialization_explicit_members": explicit_members,
        }
        self.graph_sha256 = _digest(graph_definition)
        self.register_buffer("graph_fingerprint", torch.tensor(list(bytes.fromhex(self.graph_sha256)),
                                                                dtype=torch.uint8, device=device))
        covered = sum(n > 0 for n in branch_degrees)
        self._graph_report = {
            "graph_sha256": self.graph_sha256, "catalog_items": self.item_count,
            "explicit_category_nodes": len(explicit), "category_nodes": self.category_count,
            "derived_prefix_nodes": [" > ".join(path) for path in sorted(nodes - explicit)],
            "hierarchy_child_parent_edges": len(directed_hierarchy),
            "category_directed_nonself_edges": 2 * len(directed_hierarchy),
            "category_selfloops": self.category_count,
            "category_adjacency_nonzero": int(adjacency.count_nonzero()),
            "category_degree_including_self_min": int(degree.min()),
            "category_degree_including_self_max": int(degree.max()),
            "category_degree_including_self_mean": float(degree.mean()),
            "category_degree_histogram": dict(sorted(Counter(map(int, degree.tolist())).items())),
            "raw_deduplicated_membership_edges": raw_membership_count,
            "p_nonzero": len(p_values), "p_item_coverage_count": covered,
            "p_item_coverage_fraction": covered / self.item_count,
            "p_branch_degree_histogram": dict(sorted(Counter(branch_degrees).items())),
            "p_nonempty_row_sum": 1.0, "p_padding_reserved_rows": "all zero",
            "category_initialization_memberless_nodes": sum(not m for m in explicit_members),
            "category_initialization": "mean of original item embeddings over explicit raw memberships; no-member nodes zero",
            "hierarchy_provenance": "parent-child adjacency derived from consecutive components of catalog category paths",
            "category_temporal_scope": "static catalog transductive; attribute effective times unavailable",
        }
        self._config = {
            "version": "prefix-intent-category-dual-graph-v1", "intent_window": 5,
            "intent_routing": "detached eval-mode original causal context; nearest raw L2 centroid per event position",
            "intent_edges": "j->i iff both real, same context intent and 0<i-j<=5; plus real-item selfloops",
            "intent_aggregation": "one row-normalized message step",
            "category_aggregation": "one symmetric-normalized category hierarchy step including selfloops",
            "P": "equal weights over deepest effective full-path branches for each item",
            "residual_scales": {"intent": 0.1, "category": 0.1},
            "projection_initialization": "exact zero; no random initialization",
            "application": "context-dependent sequence input only; original target/prediction embedding table retained",
            "graph_sha256": self.graph_sha256,
            "added_trainable_parameters": self.category_embeddings.numel() + self.W_I.numel() + self.W_C.numel(),
            "buffers_persistent": ["category_adjacency", "p_indices", "p_values", "raw_centroids", "graph_fingerprint"],
        }
        self.reset_stats()

    @property
    def config(self):
        return json.loads(json.dumps(self._config))

    def graph_report(self, include_edges=False):
        result = json.loads(json.dumps(self._graph_report))
        if include_edges:
            result["category_node_paths"] = [" > ".join(path) for path in self.category_paths]
            result["hierarchy_edges_child_parent_ids"] = [list(edge) for edge in self._hierarchy_edges]
        return result

    def set_centroids(self, raw):
        raw = torch.as_tensor(raw)
        if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] != self.hidden_size or not raw.is_floating_point():
            raise ValueError("raw centroids must be a nonempty floating [K,hidden] matrix")
        if not torch.isfinite(raw).all().item():
            raise ValueError("raw centroids must be finite")
        self.raw_centroids = raw.detach().to(device=self.W_I.device, dtype=self.W_I.dtype).clone()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "raw_centroids"
        if key in state_dict:
            raw = state_dict[key]
            if raw.ndim != 2 or raw.shape[1] != self.hidden_size or not raw.is_floating_point() or not torch.isfinite(raw).all().item():
                error_msgs.append("invalid persistent raw-centroid buffer in " + key)
            else:
                self.raw_centroids = torch.empty(raw.shape, device=self.W_I.device, dtype=self.W_I.dtype)
        fingerprint = state_dict.get(prefix + "graph_fingerprint")
        if fingerprint is not None and not torch.equal(fingerprint.detach().cpu(), self.graph_fingerprint.detach().cpu()):
            error_msgs.append("checkpoint category graph fingerprint differs from attached catalog")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def validate_input_ids(self, input_ids):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("dual graph needs integer [batch,length] item IDs")
        if input_ids.shape[0] < 1 or not 1 <= input_ids.shape[1] <= 50:
            raise ValueError("dual graph needs a nonempty batch and history length 1..50")
        if input_ids.device != self.W_I.device or torch.any((input_ids < 0) | (input_ids >= self.item_size)).item():
            raise ValueError("item IDs must be valid embedding rows on the dual-graph device")

    @torch.no_grad()
    def intent_adjacency(self, input_ids, base_context):
        """Return normalized adjacency [B,query,source] and detached labels.

        Rows at padding/reserved positions are zero; context nodes are event
        positions even when item identities repeat. Nothing is cached globally.
        """
        self.validate_input_ids(input_ids)
        if base_context.shape != (*input_ids.shape, self.hidden_size) or base_context.device != input_ids.device:
            raise ValueError("base context must match item batch/length/hidden/device")
        if not torch.isfinite(base_context).all().item():
            raise ValueError("base context must be finite")
        if self.raw_centroids.shape[0] == 0:
            raise ValueError("set raw centroids after original KMeans before enhanced forward")
        context = base_context.detach().to(self.raw_centroids.dtype)
        distances = (context.square().sum(dim=-1, keepdim=True) +
                     self.raw_centroids.square().sum(dim=-1) -
                     2 * torch.matmul(context, self.raw_centroids.t()))
        labels = distances.argmin(dim=-1)
        real = (input_ids > 0) & (input_ids <= self.item_count)
        length = input_ids.shape[1]
        pos = torch.arange(length, device=input_ids.device)
        lag = pos[:, None] - pos[None, :]
        window = (lag >= 0) & (lag <= 5)
        edges = (window.unsqueeze(0) & real[:, :, None] & real[:, None, :] &
                 (labels[:, :, None] == labels[:, None, :]))
        degrees = edges.sum(dim=-1)
        normalized = edges.to(context.dtype) / degrees.clamp_min(1).unsqueeze(-1)
        return normalized, labels

    def reset_stats(self, epoch=None):
        self._stats = {"epoch": epoch, "forward_calls": 0, "histories": 0,
                       "real_nodes": 0, "directed_edges_including_self": 0,
                       "nonself_edges": 0, "isolated_real_nodes": 0,
                       "histories_with_nonself_edges": 0, "max_in_degree_including_self": 0}
        self.latest_stats = None

    def stats_snapshot(self):
        result = dict(self._stats)
        nodes, histories = result["real_nodes"], result["histories"]
        result["mean_in_degree_including_self"] = result["directed_edges_including_self"] / nodes if nodes else 0.0
        result["nonself_edge_coverage"] = 1 - result["isolated_real_nodes"] / nodes if nodes else 0.0
        result["history_nonself_coverage"] = result["histories_with_nonself_edges"] / histories if histories else 0.0
        result["centroid_count"] = self.raw_centroids.shape[0]
        return result

    def forward(self, input_ids, item_embeddings, base_context):
        from intent_top2 import route
        adjacency, _, _, _ = route(self, input_ids, base_context)
        if item_embeddings.shape != (*input_ids.shape, self.hidden_size) or item_embeddings.device != input_ids.device:
            raise ValueError("item embeddings must match item batch/length/hidden/device")
        intent_messages = torch.bmm(adjacency.to(item_embeddings.dtype), item_embeddings)
        enhanced = item_embeddings + 0.1 * F.linear(intent_messages, self.W_I)
        real = (input_ids > 0) & (input_ids <= self.item_count)
        # Keep padding/reserved embeddings exactly unchanged, including signed zeros.
        enhanced = torch.where(real.unsqueeze(-1), enhanced, item_embeddings)
        with torch.no_grad():
            edges = adjacency.ne(0)
            degrees = edges.sum(dim=-1)
            nodes = real.sum()
            values = torch.stack((nodes, edges.sum(), ((degrees == 1) & real).sum(),
                                  (degrees.gt(1).any(dim=1)).sum(), degrees.max())).cpu().tolist()
        n, e, isolated, covered_histories, max_degree = map(int, values)
        self.latest_stats = {"forward_calls": 1, "histories": input_ids.shape[0], "real_nodes": n,
                             "directed_edges_including_self": e, "nonself_edges": e - n,
                             "isolated_real_nodes": isolated, "histories_with_nonself_edges": covered_histories,
                             "max_in_degree_including_self": max_degree, "centroid_count": self.raw_centroids.shape[0]}
        for key in self._stats:
            if key == "epoch":
                continue
            if key == "max_in_degree_including_self":
                self._stats[key] = max(self._stats[key], self.latest_stats[key])
            else:
                self._stats[key] += self.latest_stats[key]
        return enhanced


def attach_dual_graph(seq_model, graph):
    """Attach to original SASRec after init/hash, before optimizer construction."""
    if hasattr(seq_model, "dual_graph"):
        raise ValueError("dual graph is already attached")
    if not hasattr(seq_model, "encode_base") or not hasattr(seq_model, "item_embeddings"):
        raise ValueError("attach_dual_graph requires the dual-graph-capable SASRecModel")
    module = DualGraph(graph, seq_model.item_embeddings)
    seq_model.dual_graph = module
    seq_model.last_base_context = None
    return module.config
