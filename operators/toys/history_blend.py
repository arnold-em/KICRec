"""Redistribute past history weights using prefix behavior prototypes."""
import torch
from uniform_history import adjacency as uniform_weights

POLICY = "T_B_EVIDMARGIN"
MATCHED_MEAN = 0.015568124687609939


def policy_strength(matches, confidence):
    if POLICY == "T_B_SUPPORT125":
        return torch.where(matches == 1, .0125, .025)
    if POLICY == "T_B_MEAN1557":
        return MATCHED_MEAN
    if POLICY == "T_B_EVIDMARGIN":
        return torch.where(matches == 1, .00625 * (1. + confidence), .025)
    raise RuntimeError("Unknown archived routing policy")


@torch.no_grad()
def components(graph, ids, context, k, *, return_route=False):
    centers = graph.raw_centroids.detach()
    if k != 1 or context.shape != (*ids.shape, graph.hidden_size) or context.device != ids.device:
        raise ValueError("Expected one original prefix assignment per real position")
    if centers.ndim != 2 or centers.shape[1] != graph.hidden_size or centers.shape[0] < 2:
        raise ValueError("Missing original fitted centroids")
    uniform = uniform_weights(ids, graph.item_count, graph.config['intent_window'], graph.W_I.dtype)
    x = context.detach().to(centers.dtype)
    distances = x.square().sum(-1, keepdim=True) + centers.square().sum(-1) - 2 * (x @ centers.T)
    nearest = distances.argmin(-1, keepdim=True)
    labels = nearest.squeeze(-1)
    confidence = None
    if POLICY == "T_B_EVIDMARGIN":
        dist_first = distances.gather(-1, nearest).squeeze(-1)
        distances.scatter_(-1, nearest, torch.inf)
        dist_second, runner_up = distances.min(-1)
        spacing = (centers[labels] - centers[runner_up]).square().sum(-1)
        ratio = (dist_second - dist_first) / spacing.clamp_min(torch.finfo(x.dtype).tiny)
        confidence = torch.where(spacing > 0, ratio.clamp(0, 1), 0.).unsqueeze(-1)
    diagonal = torch.eye(ids.size(1), dtype=torch.bool, device=ids.device)
    edges = (uniform > 0) & (labels.unsqueeze(-1) == labels.unsqueeze(-2))
    raw = edges.to(uniform.dtype) / edges.sum(-1, keepdim=True).clamp_min(1)
    matched_past = edges & ~diagonal
    matches = matched_past.sum(-1, keepdim=True)
    count = ((uniform > 0) & ~diagonal).sum(-1, keepdim=True)
    self_weight = uniform.diagonal(dim1=1, dim2=2)
    routed = matched_past.to(uniform.dtype) * ((1. - self_weight).unsqueeze(-1) / matches.clamp_min(1))
    routed.diagonal(dim1=1, dim2=2).copy_(self_weight)
    strength = policy_strength(matches, confidence)
    mixed = torch.where((matches > 0) & (matches < count), uniform + strength * (routed-uniform), uniform)
    result = (uniform, raw, mixed, matches.squeeze(-1) > 0)
    if return_route:
        return (*result, routed, strength, (matches > 0) & (matches < count))
    return result


@torch.no_grad()
def record(graph, ids, uniform, raw, mixed, has_previous):
    real = (ids>0) & (ids<=graph.item_count)
    other = ~torch.eye(ids.size(1),device=ids.device,dtype=torch.bool)
    n = ((uniform>0) & other).sum(-1)
    m = ((raw>0) & other).sum(-1)
    changed = (m>0) & (m<n)
    single, multiple = changed & (m==1), changed & (m>=2)
    masses = [(w * other).sum() for w in (uniform,raw,mixed)]
    tv = (mixed-uniform).abs().sum(-1)*.5
    values = torch.stack((real.sum(),has_previous.sum(),(n>0).sum(),((n>0)&~has_previous).sum(),
                          *masses,single.sum(),multiple.sum(),(single*tv).sum(),(multiple*tv).sum()))
    graph.blend_counts.add_(values.to(torch.float64))


def summary(counts):
    rows,covered,available,fallback,u_mass,r_mass,mix_mass,single,multi,tv1,tvm=counts.tolist()
    return dict(scope='Train-mode shared graph calls, event-position exposures including repeats; scoring excluded',
                real_position_exposures=int(rows),raw_nonself_position_exposures=int(covered),
                uniform_previous_available=int(available),fallback_despite_available_history=int(fallback),
                raw_nonself_coverage=covered/max(rows,1),raw_nonself_mass_sum=r_mass,
                applied_nonself_mass_sum=mix_mass,uniform_nonself_mass_sum=u_mass,
                mean_raw_nonself_mass=r_mass/max(rows,1),mean_applied_nonself_mass=mix_mass/max(rows,1),
                single_informative_exposures=int(single),multiple_informative_exposures=int(multi),
                single_total_variation_sum=tv1,multiple_total_variation_sum=tvm)


def reference(ids, context, centers, item_count, k):
    """Scalar oracle using direct float64 pairwise geometry and Python prefix traversal."""
    if k!=1: raise ValueError(k)
    seqs=ids.detach().cpu().tolist()
    x=context.detach().cpu().double()
    cs=centers.detach().cpu().double()
    shape=(len(seqs),len(seqs[0]),len(seqs[0]))
    u=torch.zeros(shape,dtype=torch.float64)
    raw=torch.zeros_like(u)
    mix=torch.zeros_like(u)
    for b,seq in enumerate(seqs):
        labels=[]
        for t,it in enumerate(seq):
            ds=(cs-x[b,t]).square().sum(-1).tolist()
            i,j=sorted(range(len(ds)),key=ds.__getitem__)[:2]
            labels.append(i)
            if not 0<it<=item_count: continue
            valid=[s for s in range(max(0,t-5),t+1) if 0<seq[s]<=item_count]
            matched=[s for s in valid if s<t and labels[s]==i]
            u[b,t,valid]=1./len(valid)
            raw[b,t,matched+[t]]=1./(len(matched)+1)
            mix[b,t]=u[b,t]
            if 0<len(matched)<len(valid)-1:
                strength={"T_B_SUPPORT125":.0125,"T_B_EVIDMARGIN":.00625,"T_B_MEAN1557":MATCHED_MEAN}[POLICY]
                if POLICY=="T_B_EVIDMARGIN":
                    spacing=(cs[i]-cs[j]).square().sum().item()
                    confidence=min(1.,max(0.,(ds[j]-ds[i])/spacing)) if spacing else 0.
                    strength*=1.+confidence
                if len(matched)>=2 and POLICY!="T_B_MEAN1557": strength=.025
                for s in valid[:-1]:
                    mix[b,t,s]=(1-strength)/len(valid)
                    if s in matched: mix[b,t,s]+=strength*(len(valid)-1)/(len(valid)*len(matched))
    return u,raw,mix


def synthetic_check(k,device='cpu'):
    from types import SimpleNamespace
    cfg=SimpleNamespace(hidden_size=2,raw_centroids=torch.tensor([[0.,0.],[2.,0.],[8.,0.]],device=device),
                        item_count=17,W_I=torch.ones((2,2),device=device),config={'intent_window':5})
    # Last queries respectively on the boundary, on the nearest center, intermediate,
    # two matches out of three, all matches, no matches, a duplicate center.
    rows=[[0,2,2,1],[0,2,2,0],[0,2,2,.5],[0,0,2,1],[0,0,0,0],[2,2,2,0]]
    ctx=torch.zeros((len(rows),4,2),device=device)
    ctx[:,:,0]=torch.tensor(rows,device=device)
    ids=torch.tensor([[1,2,2,4]],device=device).expand(len(rows),-1)
    u,r,m,h=components(cfg,ids,ctx,k)
    for val,target in zip((u,r,m),reference(ids,ctx,cfg.raw_centroids,17,k)):
        torch.testing.assert_close(val.cpu().double(),target,rtol=1e-6,atol=2e-7)
    def infer(row,share):
        return float(((m[row,-1,0]-.25)/(share-.25)).item())
    low,high,mid,multi=infer(0,.75),infer(1,.75),infer(2,.75),infer(3,.375)
    fixed=MATCHED_MEAN
    expected={"T_B_SUPPORT125":[.0125,.0125,.0125,.025],
              "T_B_MEAN1557":[fixed]*4,
              "T_B_EVIDMARGIN":[.00625,.0125,.009375,.025]}[POLICY]
    assert all(abs(j-z)<5e-7 for j,z in zip((low,high,mid,multi),expected))
    assert torch.equal(m[4,-1],u[4,-1]) and torch.equal(m[5,-1],u[5,-1])
    assert torch.equal(m.diagonal(dim1=1,dim2=2),u.diagonal(dim1=1,dim2=2))
    delayed=ctx.clone();delayed[:,2:]=100
    assert torch.equal(components(cfg,ids,delayed,k)[2][:,:2],m[:,:2])
    cfg.raw_centroids[1].copy_(cfg.raw_centroids[0])
    # Duplicate nearest prototypes yield zero normalized confidence.
    ctx_dup=torch.zeros(1,4,2,device=device);ctx_dup[0,1:3,0]=8.
    u2,r2,m2,_=components(cfg,ids[:1],ctx_dup,k)
    for val,target in zip((u2,r2,m2),reference(ids[:1],ctx_dup,cfg.raw_centroids,17,k)):
        torch.testing.assert_close(val.cpu().double(),target,rtol=1.e-6,atol=2.e-7)
    assert abs(float((m2[0,-1,0]-.25)/.5)-expected[0])<5e-7
    return dict(policy=POLICY,single_low=low,single_high=high,single_mid=mid,multiple=multi,
                self_preserved=True,fallback_exact=True,all_matched_exact=True,multi_verified=True,
                duplicate_center_verified=True,causal_prefix_verified=True,matched_past_weight=float(m[1,-1,0]),
                current_weight=float(m[1,-1,-1]))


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
            u,raw,parent,_,route,strength,partial = components(g,ids,ctx,k,return_route=True)
            active_route = torch.where(partial,route,0.)
            corrected = g.edge_c(ids,active_route,ctx)
            actual_adjacency = parent + torch.where(partial,strength*(corrected-active_route),0.)
            expected = embs + .1 * torch.nn.functional.linear(actual_adjacency.to(embs.dtype) @ embs, g.W_I)
            real = (ids>0)&(ids<=g.item_count)
            torch.testing.assert_close(actual[:len(ids)], torch.where(real[...,None],expected,embs))
            verified=synthetic_check(k,ids.device)
            out.update(train=dict(edges_checked=int(parts[0].gt(0).sum().item()), histories=len(ids)),
                       raw_reference_verified=True, fallback_verified=True, variant_specific=True, neighbor_specific=verified)
    return out, graph.register_forward_hook(hook)


