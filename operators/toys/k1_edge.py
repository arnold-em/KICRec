"""Learn category evidence on existing same-centroid edges, with a neutral self reference."""
import hashlib
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F


class K1Edge(nn.Module):
    variant_id = 'B_C_CTX025_150'
    keep90_enabled = False
    ctx025_enabled = True
    rule_hash = '9f751e607d33e496c9c1b3544d2da133b11b29d150e25d909eacb7fd89c48b1d'
    parent_operator_sha256 = '935fdf4dd31c34ac7982b653885ee1db131dd1c90ee12861e7f9beb77e329d91'

    def __init__(self, graph, train_items):
        super().__init__()
        item, category = graph.p_indices.detach().cpu().numpy()
        total_categories = graph.category_count
        sentinel = total_categories
        membership = np.zeros((graph.item_size, total_categories + 1), dtype=bool)
        membership[item, category] = True
        counts = membership.sum(axis=1)
        width = max(1, int(counts.max()))
        assigned = np.full((graph.item_size, width), sentinel, dtype=np.int64)
        for i in np.flatnonzero(counts):
            assigned[i, :counts[i]] = np.flatnonzero(membership[i])
        seen = np.asarray(sorted(set(train_items)), dtype=np.int64)
        if len(seen) == 0 or seen.min() < 1 or seen.max() > graph.item_count:
            raise ValueError("Invalid training item set")
        df = membership[seen, :total_categories].sum(axis=0)
        idf = np.clip(np.log((len(seen) + 1) / (df + 1)) / np.log(20), 0, 1)
        idf[df == 0] = 0
        device = graph.W_I.device
        self.category_logit = nn.Parameter(graph.W_I.new_zeros(total_categories))
        self.register_buffer("assigned", torch.as_tensor(assigned, device=device), persistent=False)
        self.register_buffer("known", torch.as_tensor(membership, device=device), persistent=False)
        self.register_buffer("length", torch.as_tensor(counts.clip(min=1), dtype=graph.W_I.dtype, device=device), persistent=False)
        self.register_buffer("idf", torch.as_tensor(np.r_[idf, 0.], dtype=graph.W_I.dtype, device=device), persistent=False)
        self.register_buffer("evidence_identity", torch.tensor(list(hashlib.sha256(
            assigned.tobytes() + seen.tobytes() + np.asarray(idf, dtype="<f8").tobytes()
            + b"k1-edge-v1-self-reference-maxlag5" + bytes.fromhex(self.rule_hash)).digest()), dtype=torch.uint8, device=device))
        self.register_buffer("refinement_identity", torch.tensor([248, 142, 172, 241, 114, 133, 253, 54, 220, 6, 239, 121, 43, 23, 87, 68, 47, 105, 15, 168, 153, 233, 233, 77, 164, 242, 72, 113, 211, 161, 32, 160], dtype=torch.uint8, device=device))
        # Training diagnostics only. Periodic evaluation leaves these counters untouched.
        self.register_buffer("counts", torch.zeros(3, dtype=torch.float64, device=device), persistent=False)
        self.register_buffer("variant_counts", torch.zeros(9, dtype=torch.float64, device=device), persistent=False)
        self.train_items_count = int(len(seen))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        refinement = state_dict.get(prefix + "refinement_identity")
        if refinement is None or not torch.equal(refinement.detach().cpu(), self.refinement_identity.detach().cpu()):
            raise RuntimeError("Checkpoint has a different category correction refinement")
        key = prefix + "evidence_identity"
        fitted = state_dict.get(key)
        if fitted is None or not torch.equal(fitted.detach().cpu(), self.evidence_identity.detach().cpu()):
            raise RuntimeError("Category evidence assets differ from the ones bound to the checkpoint")
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, ids, adjacency, context):
        weight = self.idf * F.pad(self.category_logit.tanh(), (0, 1))
        ref = adjacency.diagonal(dim1=1, dim2=2)
        mass = ref
        shift = torch.zeros_like(ref)
        changes = []
        for lag in range(1, min(ids.shape[1], 6)):
            older, current = ids[:, :-lag], ids[:, lag:]
            cats = self.assigned[older]
            overlap = self.known[current.unsqueeze(-1), cats]
            base = adjacency.diagonal(offset=-lag, dim1=1, dim2=2)
            eligible = (base > 0) & (current != older) & (overlap & (self.idf[cats] > 0)).any(-1)
            score = (overlap * weight[cats]).sum(-1) / (self.length[current] * self.length[older]).sqrt()
            diff = score.expm1()
            mass = mass + F.pad(base * eligible, (lag, 0))
            shift = shift + F.pad(base * eligible * diff, (lag, 0))
            changes.append((lag, base, eligible, diff))
        # Only the self-loop and eligible past edges enter this normalizer.
        avg = shift / mass.clamp_min(torch.finfo(mass.dtype).tiny)
        out = adjacency.clone()
        out.diagonal(dim1=1, dim2=2).copy_(ref - ref * avg / (1 + avg))
        for lag, base, eligible, diff in changes:
            local = avg[:, lag:]
            delta = base * (diff - local) / (1 + local)
            out.diagonal(offset=-lag, dim1=1, dim2=2).copy_(torch.where(eligible, base + delta, base))
        delta = out-adjacency
        proposed_tv = .5*delta.abs().sum(-1)
        clipped = proposed_tv > .10
        out = torch.where(clipped[...,None], adjacency + delta*(.10/proposed_tv.clamp_min(.10))[...,None], out)
        out = adjacency + .5 * (out-adjacency)
        # All scores operate only on catalog-qualified, already-causal history edges.
        qualified = torch.zeros_like(adjacency, dtype=torch.bool)
        for lag, _, allowed, _ in changes:
            qualified.diagonal(-lag, 1, 2).copy_(allowed)
        past = torch.where(qualified, out, 0.)
        past_total = past.sum(-1)
        old_total = torch.where(qualified, adjacency, 0.).sum(-1)
        returned = torch.zeros_like(past_total)
        if self.keep90_enabled:
            decrease = (old_total - past_total).clamp_min(0)
            budget = 0.10 * old_total
            # Equivalent to d - b*d/(b+d), stably zero at d=0.
            returned = decrease.square() / (budget + decrease).clamp_min(1.e-12)
            out = out + past * (returned / past_total.clamp_min(1.e-12))[..., None] - torch.diag_embed(returned)
        multi = qualified.sum(-1) >= 2
        internal = torch.zeros_like(past_total)
        if self.ctx025_enabled:
            features = F.normalize(context.detach(), dim=-1)
            cos = features @ features.transpose(-1, -2)
            # Subtract row maximum to preserve exact identity at tied similarities.
            max_cos = torch.where(qualified, cos, -2.).amax(-1, keepdim=True)
            factor_delta = (0.5 * (cos - max_cos)).expm1()
            hist = torch.where(qualified, out, 0.)
            avg_delta = (hist * factor_delta).sum(-1, keepdim=True) / hist.sum(-1, keepdim=True).clamp_min(1.e-12)
            movement = torch.where(multi[..., None], hist * (factor_delta - avg_delta) / (1 + avg_delta), 0.)
            out = out + movement
            internal = .5 * movement.detach().abs().sum(-1)
        # The contextual stage has no effect on one-edge rows. Scale the whole
        # row displacement only when the sole eligible past item loses mass.
        losing_single = (qualified.sum(-1) == 1) & (past_total < old_total)
        out = torch.where(losing_single.unsqueeze(-1), adjacency + .5 * (out - adjacency), out)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                active = mass > ref
                self.variant_counts.add_(torch.stack((active.sum(), clipped.sum(), proposed_tv.detach().sum(), proposed_tv.detach().clamp_max(.10).sum(), returned.sum(), (returned > 1.e-6).sum(), multi.sum(), internal.sum(), (internal > 1.e-6).sum())).to(self.variant_counts))
            with torch.no_grad():
                edges = sum(eligible.sum(dtype=torch.float64) for _,_,eligible,_ in changes) if changes else ref.new_zeros(())
                self.counts.add_(torch.stack((edges, (mass > ref).sum(), (out.detach() - adjacency).abs().sum())).to(self.counts))
        return out

    def local_probe(self):
        """Exercise the actual implementation with an observed shared category, without changing training."""
        available = self.known[:, :-1].sum(0)
        k = int(((available >= 2) & (self.idf[:-1] > 0)).nonzero()[0].item())
        pair = self.known[:, k].nonzero().flatten()[:2]
        ids = pair[None, :]
        base = self.category_logit.new_tensor([[[1., 0.], [.5, .5]]])
        initial_logits = self.category_logit.detach().clone()
        counts = self.counts.clone()
        prev_mode = self.training
        self.eval()
        try:
            with torch.no_grad():
                self.category_logit.zero_()
            identity = self(ids, base, base.new_zeros((*ids.shape,2)))
            assert torch.equal(identity, base)
            derivative, = torch.autograd.grad(identity[0,1,0], self.category_logit)
            assert derivative[k] > 0 and torch.isfinite(derivative).all()
            with torch.no_grad():
                self.category_logit[k] = 1.
                changed = self(ids, base, base.new_zeros((*ids.shape,2)))
                assert changed[0,1,0] > .5 and changed[0,1,1] < .5
                assert torch.allclose(changed.sum(-1),base.sum(-1),atol=1e-6,rtol=0)
                repeat = self(ids[:,:1].expand(1,2), base, base.new_zeros((*ids.shape,2)))
                assert torch.equal(repeat,base)
            return dict(category=k, zero_identity=True, gradient=float(derivative[k].item()),
                        increased_history=float(changed[0,1,0]), decreased_self=float(changed[0,1,1]))
        finally:
            with torch.no_grad():
                self.category_logit.copy_(initial_logits)
                self.counts.copy_(counts)
            self.train(prev_mode)
