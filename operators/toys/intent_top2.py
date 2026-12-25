"""Top-2 intent routing with optional learned category-to-centroid scoring."""

import math

import torch
from torch import nn


class KnowledgeScore(nn.Module):
    def __init__(self, reference):
        super().__init__()
        # Explicit identity/zero initialization preserves the parent's RNG stream.
        width = reference.shape[-1]
        self.query = nn.Parameter(torch.eye(width, device=reference.device, dtype=reference.dtype))
        self.key = nn.Parameter(torch.zeros_like(self.query))

    def forward(self, centers, category):
        score = ((centers @ self.query) * (category @ self.key).unsqueeze(-2)).sum(-1)
        return (score / math.sqrt(category.shape[-1])).tanh()


def attach(graph, mode):
    if mode not in ('behavior', 'knowledge') or hasattr(graph, 'top2_mode'):
        raise ValueError('Invalid or duplicate Top-2 routing')
    graph.top2_mode = mode
    if mode == 'knowledge':
        graph.top2_knowledge = KnowledgeScore(graph.W_I)


def route(graph, input_ids, context):
    graph.validate_input_ids(input_ids)
    centers = graph.raw_centroids.detach()
    if len(centers) < 2:
        raise ValueError('Top-2 requires at least two fitted centers')
    with torch.no_grad():
        context = context.detach().to(centers.dtype)
        if not torch.isfinite(context).all().item():
            raise ValueError('Nonfinite routing context')
        distances = (context.square().sum(-1, keepdim=True) + centers.square().sum(-1)
                     - 2 * (context @ centers.T))
        # argmin first preserves the parent's convention for exact ties.
        first = distances.argmin(-1, keepdim=True)
        first_distance = distances.gather(-1, first).squeeze(-1)
        distances.scatter_(-1, first, float('inf'))
        second_distance, second = distances.min(-1, keepdim=True)
        second_distance = second_distance.squeeze(-1)
        indices = torch.cat((first, second), dim=-1)
        # Center logits for stable computation. The initial temperature is 1.
        logits = torch.stack((torch.zeros_like(first_distance), first_distance - second_distance), dim=-1)
        real = (input_ids > 0) & (input_ids <= graph.item_count)
        seq_len = input_ids.shape[-1]
        positions = torch.arange(seq_len, device=input_ids.device)
        lag = positions[:, None] - positions[None, :]
        allowed = real.unsqueeze(-1) & real.unsqueeze(-2)
        self_edges = allowed & (lag == 0)
        previous = allowed & (lag > 0) & (lag <= getattr(graph, 'intent_window', 5))
        margin_valid = reliable = None
        if getattr(graph, 'intent_margin', 0) > 0:
            margin_valid = real & torch.isfinite(second_distance) & (first_distance >= 0)
            margin = (second_distance - first_distance) / second_distance.clamp_min(graph.intent_margin_eps)
            reliable = margin_valid & (margin >= graph.intent_margin)
            previous = previous & reliable.unsqueeze(-1) & reliable.unsqueeze(-2)
        if graph.top2_mode == 'knowledge':
            # Direct category memberships preserve the contributing category IDs.
            # Detach category vectors from this extra path. The original KG branch still trains them.
            paths = graph.p_indices
            category = graph.category_embeddings.new_zeros((graph.item_size, graph.hidden_size))
            category.index_add_(0, paths[0], graph.p_values.unsqueeze(-1) * graph.category_embeddings[paths[1]])
            support = torch.zeros(graph.item_size, device=input_ids.device, dtype=torch.bool)
            support[paths[0]] = True
            has_knowledge = support[input_ids] & real
    if graph.top2_mode == 'knowledge':
        adjustment = graph.top2_knowledge(centers[indices], category[input_ids])
        logits = logits + adjustment.masked_fill(~has_knowledge.unsqueeze(-1), 0)
    probabilities = logits.softmax(-1)
    index0, index1 = indices.unbind(-1)
    prob0, prob1 = probabilities.unbind(-1)
    overlap = torch.zeros_like(previous, dtype=probabilities.dtype)
    for left_idx, left_prob in ((index0, prob0), (index1, prob1)):
        for right_idx, right_prob in ((index0, prob0), (index1, prob1)):
            shared = left_idx.unsqueeze(-1) == right_idx.unsqueeze(-2)
            overlap = overlap + shared * (left_prob.unsqueeze(-1) * right_prob.unsqueeze(-2))
    weights = overlap.masked_fill(~previous, 0) + self_edges.to(overlap.dtype)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1), first.squeeze(-1), margin_valid, reliable
