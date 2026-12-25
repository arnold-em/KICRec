"""Train-prefix-only, bounded KG-seeded refinement of existing raw-L2 KMeans.

This is weak semantic initialization, not supervised intention classification.
No target, validation or test labels are accepted. No model parameters are added.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def raw_centroids(index):
    value=index.reconstruct_n(0,index.ntotal)
    if hasattr(value,"detach"): value=value.detach().cpu().numpy()
    return np.ascontiguousarray(value,dtype=np.float32)


def sha_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class SemanticSeeds:
    def __init__(self, bank_path, config):
        raw = Path(bank_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != config['bank_sha256']:
            raise ValueError('Semantic bank identity mismatch')
        self.bank = json.loads(raw)
        self.config = dict(config)
        if (not 0 <= config['blend_weight'] <= 1
                or not 0 < config['maximum_seed_fraction'] <= 1
                or not 0 < config['maximum_support_fraction'] <= 1
                or type(config['K']) is not int or config['K'] < 1
                or type(config['minimum_prefix_support']) is not int or config['minimum_prefix_support'] < 1
                or type(config['refinement_iterations']) is not int or config['refinement_iterations'] < 1):
            raise ValueError('Invalid bounded semantic seed configuration')
        self.item_count = self.bank['item_count']
        self.rows = self.bank['rows']
        self.vocab = self.bank['vocabulary']
        if len(self.rows) != self.item_count + 1 or self.rows[0]:
            raise ValueError('Bad item mapping or nonneutral padding')
        for row in self.rows:
            if row != sorted(set(row)) or any(type(t) is not int or not 0 <= t < len(self.vocab) for t in row):
                raise ValueError('Bad semantic row')

    def initialize(self, x, last_observed_items, baseline_centroids):
        x = np.ascontiguousarray(x, dtype=np.float32)
        ids = np.asarray(last_observed_items)
        c = np.ascontiguousarray(baseline_centroids, dtype=np.float32).copy()
        if (x.ndim != 2 or c.ndim != 2 or len(c) != self.config['K'] or x.shape[1] != c.shape[1]
                or len(x) <= len(c) or ids.shape != (len(x),)
                or ids.dtype.kind not in 'iu' or np.any(ids <= 0)
                or np.any(ids > self.item_count) or not np.isfinite(x).all()
                or not np.isfinite(c).all()):
            raise ValueError('Bad prefix bank/last observed items/centroids')
        counts = np.bincount(ids, minlength=self.item_count + 1)
        sums = np.zeros((self.item_count + 1, x.shape[1]), dtype=np.float64)
        np.add.at(sums, ids, x)
        support = np.zeros(len(self.vocab), dtype=np.int64)
        means = np.zeros((len(self.vocab), x.shape[1]), dtype=np.float64)
        for item in np.flatnonzero(counts):
            tokens = self.rows[item]
            if tokens:
                support[tokens] += counts[item]
                means[tokens] += sums[item]
        valid = np.flatnonzero((support >= self.config['minimum_prefix_support']) &
                               (support <= len(x) * self.config['maximum_support_fraction']))
        valid = sorted(valid.tolist(), key=lambda j: (-int(support[j]), j))
        cap = max(1, int(len(c) * self.config['maximum_seed_fraction']))
        used, selected = set(), []
        alpha = self.config['blend_weight']
        for j in valid:
            if len(selected) == cap:
                break
            proposal = (means[j] / support[j]).astype(np.float32)
            # Different concept names can identify identical sample groups.
            if any(np.allclose(proposal, p, atol=1e-7, rtol=1e-6) for _, p in selected):
                continue
            distance = np.sum((baseline_centroids - proposal) ** 2, axis=1)
            if used:
                distance[list(used)] = np.inf
            k = int(np.argmin(distance))
            c[k] = (1 - alpha) * c[k] + alpha * proposal
            used.add(k)
            selected.append(({'concept_id': j, 'concept': self.vocab[j],
                              'prefix_support': int(support[j]), 'centroid_row': k}, proposal))
        covered = np.array([bool(self.rows[i]) for i in range(self.item_count + 1)])
        report = {
            'method': 'bounded_semantic_seed_refinement_v1',
            'config': self.config, 'bank_histories': len(x), 'K': len(c),
            'semantic_last_item_scope': 'last actually observed item of each Train prefix',
            'covered_histories': int(counts[covered].sum()),
            'eligible_concepts': len(valid), 'seeded_centroids': len(selected),
            'seeded_centroid_fraction': len(selected) / len(c),
            'selected_semantic_seeds': [s for s, _ in selected],
            'baseline_centroids_sha256': sha_array(baseline_centroids),
            'initialized_centroids_sha256': sha_array(c),
            'new_trainable_parameters': 0, 'target_metadata_used': False,
            'actual_psychological_intent_labels': False,
        }
        return c, report


def install(KMeans, bank_path, config, output):
    """One per-process hook; the original KMeans passes and RNG are retained."""
    if getattr(KMeans, '_semantic_guidance_installed', False):
        raise RuntimeError('Refuse duplicate semantic hook')
    import faiss
    import torch
    import torch.nn.functional as F
    seeds = SemanticSeeds(bank_path, config)
    old_train = KMeans.train
    output = Path(output)

    def train(self, x, sequence_ids):
        if not hasattr(self, 'semantic_observed_items'):
            raise RuntimeError('Trainer did not provide observed-history evidence')
        old_train(self, x, sequence_ids)
        baseline = raw_centroids(self.index)
        initial, report = seeds.initialize(x, self.semantic_observed_items, baseline)
        previous = np.asarray(self.seq2cluster, dtype=np.int64)
        if report['seeded_centroids']:
            refinement = faiss.Clustering(self.hidden_size, self.num_cluster)
            refinement.niter = config['refinement_iterations']
            refinement.nredo = 1
            refinement.seed = self.seed
            refinement.min_points_per_centroid = 0
            refinement.max_points_per_centroid = self.max_points_per_centroid
            faiss.copy_array_to_vector(initial.ravel(), refinement.centroids)
            refinement.train(x, self.index)
        actual = raw_centroids(self.index)
        if actual.shape != baseline.shape or not np.isfinite(actual).all():
            raise RuntimeError('Bad refined raw centroids')
        _, indices = self.index.search(x, 1)
        labels = np.asarray(indices[:, 0], dtype=np.int64)
        # Replace THIS epoch's ordinary membership append with refined assignments;
        # preserve the inherited accumulation across earlier epochs.
        for seq_id, k in zip(reversed(sequence_ids), reversed(previous)):
            values = self.cluster2sequences[int(k)]
            if not values or values[-1] != seq_id:
                raise RuntimeError('Original epoch membership order differs')
            values.pop()
        for seq_id, k in zip(sequence_ids, labels):
            self.cluster2sequences[int(k)].append(seq_id)
        self.seq2cluster = labels.tolist()
        self.centroids = F.normalize(torch.from_numpy(actual).to(self.device), p=2, dim=1)
        size = np.bincount(labels, minlength=self.num_cluster)
        report.update(epoch=self.semantic_epoch,
                      refined_centroids_sha256=sha_array(actual),
                      changed_row_assignments=int((previous != labels).sum()),
                      occupied_clusters=int((size > 0).sum()), empty_clusters=int((size == 0).sum()),
                      cluster_sizes=size.tolist(), largest_cluster_fraction=float(size.max() / len(x)),
                      finite=True, checkpoint_storage='existing dual_graph.raw_centroids after trainer refresh',
                      clustering_budget_note='Original 20 iterations x 5 restarts retained; up to 20 additional seeded iterations, one restart')
        self.semantic_guidance_report = report
        output.mkdir(parents=True, exist_ok=True)
        with (output / f'semantic_guidance_epoch{self.semantic_epoch:03d}.json').open('x') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        del self.semantic_observed_items

    KMeans.train = train
    KMeans._semantic_guidance_installed = True
