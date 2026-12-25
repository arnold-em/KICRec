"""Train-fold category forecasts pooled once per history profile, with bounded logit corrections."""
import numpy as np
import torch


class DistinctForecast:
    def __init__(self, asset, device, train_row_users=None):
        with np.load(asset,allow_pickle=False) as data:
            for key in ('labels','membership','forecast','prior','folds'):
                setattr(self,key,torch.as_tensor(data[key],device=device))
        self.train_users=None if train_row_users is None else torch.as_tensor(train_row_users,device=device,dtype=torch.long)

    def evidence(self, ids, users, window, decay, labels=None):
        labels=self.labels if labels is None else labels
        history=ids[:,-window:]
        prof=labels[history]
        eligible=(history>0)&(self.membership[prof].sum(-1)>0)
        # Choose only the most recent occurrence of each observed profile.
        duplicates=(prof.unsqueeze(-1)==prof.unsqueeze(-2))&eligible.unsqueeze(1)
        use=eligible&(~torch.triu(duplicates,diagonal=1).any(-1))
        decay=decay**torch.arange(history.shape[-1]-1,-1,-1,device=ids.device,dtype=torch.float32)
        fold=self.folds[users]
        future=(self.forecast[fold[:,None],prof]*(use*decay).unsqueeze(-1)).sum(1)
        total=future.sum(-1,keepdim=True)
        prior=self.prior[fold]
        conditional=torch.where(total>0,future/total.clamp_min(1.e-20),prior)
        lift=(conditional.clamp_min(1.e-9).log()-prior.clamp_min(1.e-9).log()).clamp(-2,2)
        return (lift@self.membership.T)[:,labels]

    @staticmethod
    def priority(scores, ids):
        visible = scores.detach().clone()
        visible.scatter_(1, ids, -torch.inf)
        visible[:, 0] = -torch.inf
        visible[:, -1] = -torch.inf
        top = visible.topk(12, dim=1).values
        low, high = top[:, -1:], top[:, 4:5]
        return ((scores.detach() - low) / (high - low).clamp_min(1.e-6)).clamp(0., 1.)

    def combine(self, scores, short, broad, priority):
        recent_delta = .5 * short
        broad_delta = self.positive * broad.clamp_min(0) + .5 * broad.clamp_max(0)
        return scores + priority * recent_delta + (1. - priority) * broad_delta

    def adjust(self, scores, ids, user_or_record, training_record=False):
        users = self.train_users[user_or_record] if training_record else user_or_record
        short = self.evidence(ids, users, 3, .65)
        broad = self.evidence(ids, users, 8, .75)
        return self.combine(scores, short, broad, self.priority(scores, ids))
