"""Prefix-local intent event graph plus a catalog category graph.

Attach after hashing original weights and before creating the optimizer. The
event graph is rebuilt from each input: no global interaction graph or permanent
item-intent label is stored. Category metadata is static/catalog transductive;
its paths imply hierarchy, but have no attribute effective-time annotations.
Explicit flat_genres catalogs instead use the category block of the squared
normalized movie-genre bipartite adjacency; no hierarchy or added selfloops.
"""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from kg_sampler import category_profiles
from branch_ablation import CONFIG as ABLATION, init_identity, check_identity, select_messages


def _digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


class DualGraph(nn.Module):
    def __init__(self, graph, original_item_embeddings, *, intent_scale=0.1,
                 category_scale=0.1, intent_margin=0.0, intent_window=5):
        super().__init__()
        for name, value in (("intent_scale", intent_scale),
                            ("category_scale", category_scale)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
        if isinstance(intent_margin, bool) or not isinstance(intent_margin, (int, float)) or not math.isfinite(intent_margin) or not 0 <= intent_margin <= 1:
            raise ValueError("intent_margin must be finite and within [0,1]")
        if isinstance(intent_window, bool) or not isinstance(intent_window, int) or not 0 <= intent_window <= 50:
            raise ValueError("intent_window must be an integer within [0,50]")
        self.intent_scale = float(intent_scale)
        self.category_scale = float(category_scale)
        self.intent_margin = float(intent_margin)
        self.intent_window = intent_window
        self.intent_margin_eps = 1e-12
        if not isinstance(graph, Mapping):
            raise ValueError("graph must be a parsed catalog_graph mapping")
        category_profiles(graph)  # Validate IDs, paths, category references, reserved rows.
        self.category_structure = graph.get("category_structure", "hierarchical_paths")
        flat = self.category_structure == "flat_genres"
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
        if not flat:
            # Preserve the original Amazon path and floating-point operations.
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
            effective = paths if flat else {path for path in paths if len(path) >= 2}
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
        self._flat_graph_details = None
        if flat:
            # B contains only actual deduplicated movie-genre memberships.
            # P = D_i^-1 B; A_C = D_c^-1/2 B^T D_i^-1 B D_c^-1/2.
            # Zero-degree rows/columns stay zero. No I or second normalization.
            membership = torch.zeros((self.item_size, self.category_count), dtype=torch.float64)
            membership[p_indices[0], p_indices[1]] = 1.0
            item_degree = membership.sum(dim=1)
            category_degree = membership.sum(dim=0)
            p_dense = membership / item_degree.clamp_min(1).unsqueeze(1)
            adjacency = membership.t().matmul(p_dense)
            denominator = torch.sqrt(category_degree[:, None] * category_degree[None, :])
            normalized = adjacency / denominator.clamp_min(1)
            stored_dtype = original_item_embeddings.weight.dtype
            b_definition = {"shape": [self.item_size, self.category_count],
                            "indices": [p_items, p_categories], "values": "binary one"}
            p_definition = {"shape": [self.item_size, self.category_count],
                            "indices": [p_items, p_categories],
                            "values": p_weights.to(dtype=stored_dtype).tolist()}
            a_definition = {"shape": [self.category_count, self.category_count],
                            "dtype": str(stored_dtype),
                            "values": normalized.to(dtype=stored_dtype).tolist()}
            self._flat_graph_details = {
                "movie_genre_B": b_definition, "movie_genre_P": p_definition,
                "category_normalized_adjacency": a_definition,
            }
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
        if flat:
            graph_definition.update({
                "category_structure": "flat_genres",
                "normalization": "D_c^-1/2 B^T D_i^-1 B D_c^-1/2",
                "movie_genre_B_sha256": _digest(b_definition),
                "movie_genre_P_sha256": _digest(p_definition),
                "category_normalized_adjacency_sha256": _digest(a_definition),
            })
        self.graph_sha256 = _digest(graph_definition)
        self.register_buffer("graph_fingerprint", torch.tensor(list(bytes.fromhex(self.graph_sha256)),
                                                                dtype=torch.uint8, device=device))
        covered = sum(n > 0 for n in branch_degrees)
        self._graph_report = {
            "graph_sha256": self.graph_sha256, "catalog_items": self.item_count,
            "category_structure": self.category_structure,
            "explicit_category_nodes": len(explicit), "category_nodes": self.category_count,
            "derived_prefix_nodes": [" > ".join(path) for path in sorted(nodes - explicit)],
            "hierarchy_child_parent_edges": len(directed_hierarchy),
            "category_directed_nonself_edges": int(adjacency.count_nonzero() - adjacency.diagonal().count_nonzero()) if flat else 2 * len(directed_hierarchy),
            "category_selfloops": int(adjacency.diagonal().count_nonzero()) if flat else self.category_count,
            "category_adjacency_nonzero": int(adjacency.count_nonzero()),
            "category_degree_including_self_min": None if flat else int(degree.min()),
            "category_degree_including_self_max": None if flat else int(degree.max()),
            "category_degree_including_self_mean": None if flat else float(degree.mean()),
            "category_degree_histogram": None if flat else dict(sorted(Counter(map(int, degree.tolist())).items())),
            "raw_deduplicated_membership_edges": raw_membership_count,
            "p_nonzero": len(p_values), "p_item_coverage_count": covered,
            "p_item_coverage_fraction": covered / self.item_count,
            "p_branch_degree_histogram": dict(sorted(Counter(branch_degrees).items())),
            "p_nonempty_row_sum": 1.0, "p_padding_reserved_rows": "all zero",
            "category_initialization_memberless_nodes": sum(not m for m in explicit_members),
            "category_initialization": "mean of original item embeddings over explicit raw memberships; no-member nodes zero",
            "hierarchy_provenance": "none; flat observed movie-genre memberships" if flat else "parent-child adjacency derived from consecutive components of catalog category paths",
            "category_temporal_scope": "static catalog transductive; attribute effective times unavailable",
        }
        if flat:
            self._graph_report.update({
                "category_relation": "two-step genre-movie-genre return/co-membership, not semantic hierarchy",
                "category_normalization": "D_c^-1/2 B^T D_i^-1 B D_c^-1/2",
                "category_selfloops_added": 0,
                "category_diagonal_origin": "natural genre-movie-same-genre return paths",
                "bipartite_membership_nonzero": raw_membership_count,
                "bipartite_item_degree_histogram": dict(sorted(Counter(branch_degrees).items())),
                "bipartite_category_degrees": list(map(int, category_degree.tolist())),
                "movie_genre_B_sha256": _digest(b_definition),
                "movie_genre_P_sha256": _digest(p_definition),
                "category_normalized_adjacency_sha256": _digest(a_definition),
                "P_definition": "D_i^-1 B over actual flat genres; zero rows stay zero",
            })
        self._config = {
            "version": "prefix-intent-category-dual-graph-v2", "intent_window": self.intent_window,
            "category_structure": self.category_structure,
            "intent_routing": "detached eval-mode original causal context; nearest raw L2 centroid per event position",
            "intent_edges": "j->i iff both real, same context intent and 0<i-j<=intent_window; with intent_margin>0 both endpoints must be reliable; always retain real-item selfloops",
            "intent_margin": self.intent_margin,
            "intent_reliability_filter_enabled": self.intent_margin > 0,
            "intent_margin_formula": "(raw_squared_L2_d2 - raw_squared_L2_d1) / max(raw_squared_L2_d2, eps)",
            "intent_margin_eps": self.intent_margin_eps,
            "intent_margin_validity": "two distinct centroid rows; both distances finite; 0<=d1<=d2; otherwise unreliable",
            "intent_margin_zero_behavior": "exact legacy edge logic; no nearest-two evaluation or reliability filtering",
            "intent_aggregation": "one row-normalized message step",
            "category_aggregation": "D_c^-1/2 B^T D_i^-1 B D_c^-1/2; bipartite squared CC block, no added I or renormalization" if flat else "one symmetric-normalized category hierarchy step including selfloops",
            "P": "D_i^-1 B over actual flat genres" if flat else "equal weights over deepest effective full-path branches for each item",
            "residual_scales": {"intent": self.intent_scale, "category": self.category_scale},
            "projection_initialization": "exact zero; no random initialization",
            "application": "context-dependent sequence input only; original target/prediction embedding table retained",
            "graph_sha256": self.graph_sha256,
            "added_trainable_parameters": self.category_embeddings.numel() + self.W_I.numel() + self.W_C.numel(),
            "buffers_persistent": ["category_adjacency", "p_indices", "p_values", "raw_centroids", "graph_fingerprint"],
        }
        if flat:
            self._config.update({
                "category_normalization": "D_c^-1/2 B^T D_i^-1 B D_c^-1/2",
                "category_selfloops_added": 0,
                "movie_genre_B_sha256": _digest(b_definition),
                "movie_genre_P_sha256": _digest(p_definition),
                "category_normalized_adjacency_sha256": _digest(a_definition),
            })
        init_identity(self)
        self.reset_stats()

    @property
    def config(self):
        return json.loads(json.dumps(self._config))

    def graph_report(self, include_edges=False):
        result = json.loads(json.dumps(self._graph_report))
        if include_edges:
            result["category_node_paths"] = [" > ".join(path) for path in self.category_paths]
            result["hierarchy_edges_child_parent_ids"] = [list(edge) for edge in self._hierarchy_edges]
            if self._flat_graph_details is not None:
                result.update(json.loads(json.dumps(self._flat_graph_details)))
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
        check_identity(state_dict, prefix)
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
        normalized, labels, _, _ = self._intent_adjacency(input_ids, base_context)
        return normalized, labels

    @torch.no_grad()
    def _intent_adjacency(self, input_ids, base_context):
        """Also return margin validity/reliability for this call's graph stats.

        None means the margin filter is disabled, not that all positions were
        measured reliable. Discrete routing remains detached in both modes.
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
        window = (lag >= 0) & (lag <= self.intent_window)
        edges = (window.unsqueeze(0) & real[:, :, None] & real[:, None, :] &
                 (labels[:, :, None] == labels[:, None, :]))
        valid = reliable = None
        if self.intent_margin > 0:
            valid = torch.zeros_like(real)
            reliable = torch.zeros_like(real)
            if self.raw_centroids.shape[0] >= 2:
                nearest = distances.topk(2, dim=-1, largest=False, sorted=True).values
                d1, d2 = nearest.unbind(dim=-1)
                valid = real & torch.isfinite(nearest).all(dim=-1) & (d1 >= 0) & (d2 >= d1)
                margin = (d2 - d1) / d2.clamp_min(self.intent_margin_eps)
                reliable = valid & (margin >= self.intent_margin)
            # Keep selfloops even when routing confidence is unavailable/low.
            confidence_edges = reliable[:, :, None] & reliable[:, None, :]
            edges = edges & (confidence_edges | (lag == 0).unsqueeze(0))
        degrees = edges.sum(dim=-1)
        normalized = edges.to(context.dtype) / degrees.clamp_min(1).unsqueeze(-1)
        return normalized, labels, valid, reliable

    def reset_stats(self, epoch=None):
        self._stats = {"ablation_intent_nonzero_exposures": 0, "ablation_kg_nonzero_exposures": 0, "ablation_both_nonzero_exposures": 0, "ablation_effective_intent_sum2": 0., "ablation_effective_kg_sum2": 0., "epoch": epoch, "forward_calls": 0, "histories": 0,
                       "real_nodes": 0, "directed_edges_including_self": 0,
                       "nonself_edges": 0, "isolated_real_nodes": 0,
                       "histories_with_nonself_edges": 0, "max_in_degree_including_self": 0,
                       "graph_intent_reliability_checked_nodes": 0,
                       "graph_intent_margin_valid_nodes": 0,
                       "graph_intent_reliable_nodes": 0}
        self.latest_stats = None

    def stats_snapshot(self):
        result = dict(self._stats)
        result["branch_ablation"] = dict(ABLATION)
        nodes, histories = result["real_nodes"], result["histories"]
        result["mean_in_degree_including_self"] = result["directed_edges_including_self"] / nodes if nodes else 0.0
        result["nonself_edge_coverage"] = 1 - result["isolated_real_nodes"] / nodes if nodes else 0.0
        result["history_nonself_coverage"] = result["histories_with_nonself_edges"] / histories if histories else 0.0
        result["centroid_count"] = self.raw_centroids.shape[0]
        checked = result["graph_intent_reliability_checked_nodes"]
        result["graph_intent_reliable_fraction"] = result["graph_intent_reliable_nodes"] / checked if checked else None
        result["graph_intent_reliability_filter_enabled"] = self.intent_margin > 0
        result["intent_margin"] = self.intent_margin
        result["intent_window"] = self.intent_window
        result["residual_scales"] = {"intent": self.intent_scale, "category": self.category_scale}
        return result

    def forward(self, input_ids, item_embeddings, base_context, return_messages=False):
        adjacency, _, margin_valid, reliable = self._intent_adjacency(input_ids, base_context)
        if item_embeddings.shape != (*input_ids.shape, self.hidden_size) or item_embeddings.device != input_ids.device:
            raise ValueError("item embeddings must match item batch/length/hidden/device")
        intent_messages = torch.bmm(adjacency.to(item_embeddings.dtype), item_embeddings)
        category_messages = torch.matmul(self.category_adjacency, self.category_embeddings)
        p = torch.sparse_coo_tensor(self.p_indices, self.p_values,
                                    (self.item_size, self.category_count), device=self.W_C.device).coalesce()
        item_category_messages = torch.sparse.mm(p, category_messages)[input_ids.long()]
        di = self.intent_scale * F.linear(intent_messages, self.W_I)
        dk = self.category_scale * F.linear(item_category_messages, self.W_C)
        di, dk = select_messages(di, dk)
        enhanced = item_embeddings if not ABLATION["intent_enabled"] and not ABLATION["kg_enabled"] else item_embeddings + di + dk
        real = (input_ids > 0) & (input_ids <= self.item_count)
        # Keep padding/reserved embeddings exactly unchanged, including signed zeros.
        enhanced = torch.where(real.unsqueeze(-1), enhanced, item_embeddings)
        with torch.no_grad():
            edges = adjacency.ne(0)
            degrees = edges.sum(dim=-1)
            nodes = real.sum()
            values = torch.stack((nodes, edges.sum(), ((degrees == 1) & real).sum(),
                                  (degrees.gt(1).any(dim=1)).sum(), degrees.max(),
                                  margin_valid.sum() if margin_valid is not None else nodes.new_zeros(()),
                                  reliable.sum() if reliable is not None else nodes.new_zeros(()))).cpu().tolist()
        n, e, isolated, covered_histories, max_degree, valid_n, reliable_n = map(int, values)
        self.latest_stats = {"forward_calls": 1, "histories": input_ids.shape[0], "real_nodes": n,
                             "directed_edges_including_self": e, "nonself_edges": e - n,
                             "isolated_real_nodes": isolated, "histories_with_nonself_edges": covered_histories,
                             "max_in_degree_including_self": max_degree, "centroid_count": self.raw_centroids.shape[0],
                             "graph_intent_reliability_checked_nodes": n if self.intent_margin > 0 else 0,
                             "graph_intent_margin_valid_nodes": valid_n,
                             "graph_intent_reliable_nodes": reliable_n}
        with torch.no_grad():
            ai = di.detach().float().square().sum(-1)
            ak = dk.detach().float().square().sum(-1)
            self.latest_stats.update(ablation_intent_nonzero_exposures=int(((ai > 0) & real).sum()),
                ablation_kg_nonzero_exposures=int(((ak > 0) & real).sum()),
                ablation_both_nonzero_exposures=int(((ai > 0) & (ak > 0) & real).sum()),
                ablation_effective_intent_sum2=float(ai[real].sum(dtype=torch.float64)),
                ablation_effective_kg_sum2=float(ak[real].sum(dtype=torch.float64)))
        for key in self._stats:
            if key == "epoch":
                continue
            if key == "max_in_degree_including_self":
                self._stats[key] = max(self._stats[key], self.latest_stats[key])
            else:
                self._stats[key] += self.latest_stats[key]
        if return_messages:
            zero = torch.zeros_like(di)
            return enhanced, torch.where(real.unsqueeze(-1), di, zero), torch.where(real.unsqueeze(-1), dk, zero)
        return enhanced


def attach_dual_graph(seq_model, graph, *, intent_scale=0.1, category_scale=0.1,
                      intent_margin=0.0, intent_window=5):
    """Attach to original SASRec after init/hash, before optimizer construction."""
    if hasattr(seq_model, "dual_graph"):
        raise ValueError("dual graph is already attached")
    if not hasattr(seq_model, "encode_base") or not hasattr(seq_model, "item_embeddings"):
        raise ValueError("attach_dual_graph requires the dual-graph-capable SASRecModel")
    module = DualGraph(graph, seq_model.item_embeddings, intent_scale=intent_scale,
                       category_scale=category_scale, intent_margin=intent_margin,
                       intent_window=intent_window)
    seq_model.dual_graph = module
    seq_model.last_base_context = None
    return module.config
