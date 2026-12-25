"""Exercise original paper operators on a small synthetic prefix. No training or network."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("beauty", "sports", "toys", "ml1m")


def graph_input(domain):
    """Construct only the interface used by the archived event and category methods."""
    # Items 1, 2 and 3 share different labels with the current item 4.
    # Other items make the label counts nontrivial, without an evaluation history.
    catalog = {1: (0,), 2: (1,), 3: (0, 2), 4: (0, 1), 5: (2,), 6: (3,)}
    catalog.update({i: (3,) for i in range(7, 21)})
    membership = torch.tensor([(i, label) for i, labels in catalog.items() for label in labels])
    centers = torch.zeros(3, 64)
    centers[0, 0], centers[1, 1], centers[2, 2] = 3, 3, 3
    graph = SimpleNamespace(
        raw_centroids=centers, W_I=torch.eye(64), item_count=20, item_size=22,
        category_count=4, p_indices=membership.T.contiguous(),
        intent_window=5, intent_margin=0.1 if domain == "ml1m" else 0.0,
        intent_margin_eps=1e-12, hidden_size=64, config={"intent_window": 5},
    )

    def check_ids(ids):
        if ids.ndim != 2 or ids.dtype != torch.long or not torch.all((ids >= 0) & (ids <= 20)):
            raise ValueError("Expected item IDs from the demonstration catalog")
    graph.validate_input_ids = check_ids
    ids = torch.tensor([[0, 1, 5, 2, 3, 1, 4], [0, 0, 0, 0, 1, 6, 4]])
    states = centers[torch.tensor([[0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 2, 0]])].clone()
    states[0, 3, 4] = 0.4
    return graph, ids, states


def make_route(domain, graph):
    import dual_graph
    seen = list(range(1, 21))
    if domain in ("beauty", "toys"):
        from history_blend import components
        from k1_edge import K1Edge
        graph.edge_c = K1Edge(graph, seen).eval()
        graph._config = {"centers_per_event": 1}
        graph.training = False
        graph.knowledge_c_enabled = True

        def route(ids, states):
            pre = components(graph, ids, states, 1)[2]
            post, _ = dual_graph.DualGraph.intent_adjacency(graph, ids, states)
            return pre, post
        return route, graph.edge_c.category_logit
    if domain == "ml1m":
        from adjustable_edge import IntentPool
        # Training histories passed to this operator reserve the final two positions.
        pool = IntentPool(graph, [seen + [1, 2]], k=1, use_knowledge=True).eval()

        def route(ids, states):
            pre = dual_graph.DualGraph._intent_adjacency(graph, ids, states)[0]
            return pre, pool.reweight(ids, pre)
        return route, pool.logit
    import intent_top2
    intent_top2.attach(graph, "behavior")

    def route(ids, states):
        pre = intent_top2.route(graph, ids, states)[0]
        return pre, pre  # Sports applies KIC to scores after the final encoder call.
    return route, None


def test_sports_scores(ids):
    from distinct_forecast import DistinctForecast
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        asset = Path(tmp) / "tiny.npz"
        labels = np.arange(22) % 3
        labels[[0, -1]] = 3
        membership = np.vstack((np.eye(3), np.zeros(3))).astype(np.float32)
        np.savez(asset, labels=labels, membership=membership, forecast=membership[None],
                 prior=np.full((1, 3), 1/3, np.float32), folds=np.zeros(2, np.int64))
        model = DistinctForecast(asset, "cpu")
        model.positive = 0.75
        scores = torch.linspace(-1, 1, 22).repeat(2, 1)
        users = torch.arange(len(ids))
        corrected = model.adjust(scores, ids, users)
        assert (corrected - scores).abs().max() > 0 and torch.isfinite(corrected).all()
        check = model.adjust(scores, torch.zeros_like(ids), users)
        torch.testing.assert_close(check, scores)
        print("Max synthetic score change", abs(corrected - scores).max().item())


def check_gate(states, domain):
    from gated_attention import GatedAttentionExtension
    gate = GatedAttentionExtension().eval()
    assert len(gate.gates) == (3 if domain == "ml1m" else 2)
    for layer, linear in enumerate(gate.gates):
        values = torch.randn_like(states, requires_grad=True)
        out = gate(layer, states, values)
        torch.testing.assert_close(out, torch.sigmoid(linear(states)) * values)
        grad = torch.autograd.grad(out.sum(), linear.weight)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def main(domain):
    # The experiment sources use top-level sibling imports. Use one domain per process.
    sys.path.insert(0, str(ROOT / "operators" / domain))
    torch.set_num_threads(1)
    torch.manual_seed(2022)
    graph, ids, states = graph_input(domain)
    check_gate(states, domain)
    route, coeff = make_route(domain, graph)
    if coeff is not None:
        with torch.no_grad():
            coeff.copy_(torch.tensor([0.8, -0.65, 0.35, 0.0]))
    before, after = route(ids, states)
    for w in (before, after):
        assert torch.isfinite(w).all() and w.min() >= -1e-7
        torch.testing.assert_close(w.sum(-1), ids.ne(0).float(), rtol=0, atol=2e-6)
        assert torch.equal(w, w.tril())
        assert torch.count_nonzero(w * (ids == 0).unsqueeze(1)) == 0
        assert torch.count_nonzero(w.tril(diagonal=-6)) == 0
        assert torch.count_nonzero(w[before == 0]) == 0
    # Use a different last event and verify all earlier outputs.
    ids_new, states_new = ids.clone(), states.clone()
    ids_new[:, -1], states_new[:, -1] = 5, graph.raw_centroids[1]
    for first, second in zip((before, after), route(ids_new, states_new)):
        torch.testing.assert_close(first[:, :-1], second[:, :-1])
    if coeff is None:
        torch.testing.assert_close(after, before)
        test_sports_scores(ids)
    else:
        assert not torch.equal(before, after)
        loss = (after * torch.arange(after.shape[-1])).sum()
        grad = torch.autograd.grad(loss, coeff)[0]
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        if domain == "ml1m":
            torch.testing.assert_close(before.diagonal(dim1=1, dim2=2), after.diagonal(dim1=1, dim2=2))
    print(domain, "synthetic example only")
    for label, w in (("BIR", before), ("After KIC", after)):
        print(label, [round(x, 7) for x in w[0, -1].detach().tolist()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    main(parser.parse_args().domain)
