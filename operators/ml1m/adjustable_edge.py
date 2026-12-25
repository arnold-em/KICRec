"""One/two existing intent centers per history position, optional category edge evidence."""
from types import MethodType
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import intent_top2


class IntentPool(nn.Module):
    def __init__(self, graph, histories, k=1, use_knowledge=False):
        super().__init__()
        self.configure(k, use_knowledge)
        self.window = graph.intent_window
        pairs = graph.p_indices.detach().cpu().numpy()
        members = [set() for _ in range(graph.item_size)]
        for item, category in zip(*pairs):
            members[item].add(int(category))
        train_items = set(i for row in histories for i in row[:-2])
        count = np.zeros(graph.category_count)
        for item in train_items:
            for category in members[item]:
                count[category] += 1
        specificity = np.where(count>0, np.clip(np.log((len(train_items)+1)/(count+1))/math.log(20),0,1),0)
        profiles = [tuple(sorted(row)) for row in members]
        unique = sorted(set(profiles))
        index = {row:i for i,row in enumerate(unique)}
        # Pick the least prevalent shared category, break tied specificity by raw support then ID.
        # The lookup is independent of trainable coefficients and held-out labels.
        table = np.full((len(unique),len(unique)), graph.category_count, dtype=np.int32)
        sets = [set(row) for row in unique]
        for i, categories in enumerate(sets):
            for j in range(i+1):
                same = categories & sets[j]
                if same:
                    cat = min(same, key=lambda c:(-specificity[c], count[c],c))
                    if specificity[cat]>0:
                        table[i,j]=table[j,i]=cat
        device=graph.W_I.device
        self.register_buffer('profile',torch.tensor([index[row] for row in profiles],device=device),persistent=False)
        self.register_buffer('shared',torch.as_tensor(table,device=device),persistent=False)
        self.register_buffer('specificity',torch.tensor(specificity,device=device,dtype=graph.W_I.dtype),persistent=False)
        self.logit=nn.Parameter(torch.zeros_like(self.specificity))

    def configure(self, k, use_knowledge):
        if k not in (1,2):
            raise ValueError('position center count must be 1 or 2')
        self.k, self.use_knowledge = k, use_knowledge

    def reweight(self, ids, weights):
        profiles=self.profile[ids]
        score=F.pad(self.specificity*self.logit.tanh(),(0,1))
        total=torch.zeros_like(ids,dtype=weights.dtype)
        difference=torch.zeros_like(total)
        parts=[]
        for lag in range(1,min(self.window+1,ids.size(1))):
            left,right=profiles[:,lag:],profiles[:,:-lag]
            # Include all distinct edges with category information in the denominator,
            # so shared evidence can compete with neighbors having no shared category.
            legal=(ids[:,lag:]!=ids[:,:-lag]) & (self.shared[left,left]<self.logit.numel()) & (self.shared[right,right]<self.logit.numel())
            edge=weights.diagonal(-lag,1,2)
            active=edge*legal
            correction=score[self.shared[left,right].long()].expm1()
            total=total+F.pad(active,(lag,0))
            difference=difference+F.pad(active*correction,(lag,0))
            parts.append((lag,legal,edge,correction))
        avg=difference/total.clamp_min(torch.finfo(weights.dtype).tiny)
        out=weights.clone()
        for lag,legal,edge,correction in parts:
            shift=avg[:,lag:]
            out.diagonal(-lag,1,2).copy_(edge+torch.where(legal,edge*(correction-shift)/(1+shift),0.))
        return out


def route(graph, ids, context):
    pool=graph.intent_pool
    result=(type(graph)._intent_adjacency(graph,ids,context) if pool.k==1 else intent_top2.route(graph,ids,context))
    adj, labels, valid, reliable=result
    return (pool.reweight(ids,adj) if pool.use_knowledge else adj),labels,valid,reliable


def attach(graph, histories, k=1, use_knowledge=False):
    if hasattr(graph,'intent_pool'):
        raise ValueError('intent pool already installed')
    intent_top2.attach(graph,'behavior')
    graph.intent_pool=IntentPool(graph,histories,k,use_knowledge)
    graph._intent_adjacency=MethodType(route,graph)
    return graph.intent_pool
