"""Fixed 75% uniform, 25% behavior-routed causal event histories."""
import math
import torch
from uniform_history import adjacency as uniform_weights
from intent_top2 import route as behavior_top2


@torch.no_grad()
def components(graph, ids, context, k):
    if context.shape != (*ids.shape, graph.hidden_size) or context.device != ids.device:
        raise ValueError("Each event must have a matching original encoder context")
    centers = graph.raw_centroids.detach()
    if centers.ndim != 2 or centers.shape[1] != graph.hidden_size or centers.shape[0] < k:
        raise ValueError("Missing original fitted centroids")
    uniform = uniform_weights(ids, graph.item_count, graph.config['intent_window'], graph.W_I.dtype)
    if k == 1:
        context = context.detach().to(centers.dtype)
        d = context.square().sum(-1, keepdim=True) + centers.square().sum(-1) - 2 * (context @ centers.T)
        labels = d.argmin(-1)
        edges = (uniform > 0) & (labels[:, :, None] == labels[:, None, :])
        raw = edges.to(uniform.dtype) / edges.sum(-1, keepdim=True).clamp_min(1)
    elif k == 2:
        raw, _, _, _ = behavior_top2(graph, ids, context)
    else:
        raise ValueError("Expected one or two centroids per position")
    diagonal = torch.eye(ids.size(1), device=ids.device, dtype=torch.bool)
    has_previous = ((raw > 0) & ~diagonal).any(-1)
    mixed = torch.where(has_previous.unsqueeze(-1), 0.75 * uniform + 0.25 * raw, uniform)
    return uniform, raw, mixed, has_previous


@torch.no_grad()
def record(graph, ids, uniform, raw, mixed, has_previous):
    real = (ids > 0) & (ids <= graph.item_count)
    offdiag = ~torch.eye(ids.size(1), device=ids.device, dtype=torch.bool)
    history_available = (uniform.gt(0) & offdiag).any(-1)
    masses = [(w * offdiag).sum() for w in (uniform, raw, mixed)]
    vals = torch.stack((real.sum(), has_previous.sum(), history_available.sum(),
                        (history_available & ~has_previous).sum(), *masses)).to(torch.float64)
    graph.blend_counts.add_(vals)


def summary(counts):
    rows, covered, available, fallback, u_mass, r_mass, mix_mass = counts.tolist()
    return dict(scope='Train-mode shared graph calls, event-position exposures including repeats; scoring excluded',
                real_position_exposures=int(rows), raw_nonself_position_exposures=int(covered),
                uniform_previous_available=int(available), fallback_despite_available_history=int(fallback),
                raw_nonself_coverage=covered/max(rows,1), raw_nonself_mass_sum=r_mass,
                applied_nonself_mass_sum=mix_mass, uniform_nonself_mass_sum=u_mass,
                mean_raw_nonself_mass=r_mass/max(rows,1), mean_applied_nonself_mass=mix_mass/max(rows,1))


def reference(ids, context, centers, item_count, k):
    """Scalar oracle, independent pair construction and explicit per-row normalization."""
    ids = ids.detach().cpu().tolist()
    context, centers = context.detach().cpu().double(), centers.detach().cpu().double()
    u = torch.zeros((len(ids),len(ids[0]),len(ids[0])),dtype=torch.float64)
    r = torch.zeros_like(u)
    mixed = torch.zeros_like(u)
    for b, seq in enumerate(ids):
        assignments = []
        for t, item in enumerate(seq):
            distances=(centers-context[b,t]).square().sum(-1).tolist()
            order=sorted(range(len(centers)),key=distances.__getitem__)[:k]
            n=[math.exp(distances[order[0]]-distances[j]) for j in order]
            assignments.append({j:v/sum(n) for j,v in zip(order,n)})
            if not (0 < item <= item_count):
                continue
            valid=[s for s in range(max(0,t-5),t+1) if 0<seq[s]<=item_count]
            u[b,t,valid] = 1./len(valid)
            for s in valid:
                r[b,t,s] = 1. if s==t else sum(value*assignments[s].get(j,0.) for j,value in assignments[t].items())
            r[b,t] /= r[b,t].sum()
            mixed[b,t] = .75*u[b,t]+.25*r[b,t] if r[b,t,:t].gt(0).any() else u[b,t]
    return u,r,mixed


def install_probe(graph, k):
    """Check a real Train graph call and a deterministic fallback/repeat fixture."""
    out={}
    def hook(g, inputs, actual):
        if out or not g.training:
            return
        ids, embs, ctx = [v[:4] for v in inputs]
        with torch.no_grad():
            parts = components(g,ids,ctx,k)
            oracle = reference(ids,ctx,g.raw_centroids,g.item_count,k)
            for current, target in zip(parts,oracle):
                torch.testing.assert_close(current.cpu().double(), target, rtol=1.e-4, atol=1.e-5)
            corrected = g.edge_c(ids, parts[1], ctx)
            mixed = torch.where(parts[3][..., None], .75*parts[0]+.25*corrected, parts[0])
            expected = embs + .1 * torch.nn.functional.linear(mixed.to(embs.dtype) @ embs, g.W_I)
            real = (ids>0)&(ids<=g.item_count)
            torch.testing.assert_close(actual[:len(ids)], torch.where(real[...,None],expected,embs))
            synthetic_check(k,ids.device)
            out.update(train=dict(edges_checked=int(parts[0].gt(0).sum().item()), histories=len(ids)),
                       raw_reference_verified=True, fallback_verified=True)
    return out, graph.register_forward_hook(hook)


def synthetic_check(k, device='cpu'):
    from types import SimpleNamespace
    cfg=SimpleNamespace(hidden_size=2,raw_centroids=torch.tensor([[0.,0.],[1.,0.],[9.,0.],[10.,0.]],device=device),
                        item_count=9, W_I=torch.ones((2,2),device=device),config={'intent_window':5},top2_mode='behavior')
    cfg.validate_input_ids=lambda ids: None
    ctx=torch.tensor([[[0.,0.],[10.,0.],[0.,0.],[0.,0.],[0.,0.],[10.,0.],[10.,0.],[.25,0.]]], device=device)
    ids=torch.tensor([[1,2,1,0,10,3,3,4]],device=device)
    u,r,m,s=components(cfg,ids,ctx,k)
    for actual,expected in zip((u,r,m), reference(ids,ctx,cfg.raw_centroids,9,k)):
        torch.testing.assert_close(actual.cpu().double(),expected,atol=5.e-7,rtol=2.e-6)
    assert not s[0,1] and torch.equal(m[0,1],u[0,1]) and bool(s[0,2])
    assert not torch.equal(m[0,2],u[0,2]) and m[0,2,0]>0
    assert m[0,3].sum()==0 and m[0,4].sum()==0 and m[0,7,0]==0
    return True
