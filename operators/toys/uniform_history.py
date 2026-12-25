"""Causal event-position averaging for the A-only history aggregation control."""
import torch


def adjacency(ids, item_count, window, dtype):
    real = (ids > 0) & (ids <= item_count)
    positions = torch.arange(ids.size(1), device=ids.device)
    lag = positions[:, None] - positions[None, :]
    valid = real[:, :, None] & real[:, None, :] & ((lag >= 0) & (lag <= window))
    return valid.to(dtype) / valid.sum(dim=-1, keepdim=True).clamp_min(1)


def verify_rows(ids, item_count, window, actual):
    """Cross-check every row of a small actual batch against a scalar CPU oracle."""
    values = ids.detach().cpu().tolist()
    expected = torch.zeros(actual.shape, dtype=actual.dtype, device='cpu')
    repeated_support = 0
    for b, row in enumerate(values):
        for t, item in enumerate(row):
            if 0 < item <= item_count:
                support = [j for j in range(max(0, t-window), t+1) if 0 < row[j] <= item_count]
                expected[b, t, support] = 1.0 / len(support)
                repeated_support += len(support) - len({row[j] for j in support})
    torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=1e-7)
    return dict(histories=len(values), events_checked=ids.numel(),
                edges_checked=int(expected.gt(0).sum()), repeated_event_supports=repeated_support)


def install_probe(graph):
    """Read the actual first Train invocation and its production output before any step."""
    results = {}
    @torch.no_grad()
    def verify(module, inputs, output):
        if results:
            return
        ids, items, _context = inputs
        sample = ids[:4]
        w = adjacency(sample, module.item_count, module.config['intent_window'], items.dtype)
        results['train'] = verify_rows(sample, module.item_count, module.config['intent_window'], w)
        expected = items[:len(sample)] + 0.1 * torch.nn.functional.linear(
            torch.bmm(w, items[:len(sample)]), module.W_I)
        real = (sample > 0) & (sample <= module.item_count)
        expected = torch.where(real[..., None], expected, items[:len(sample)])
        torch.testing.assert_close(output[:len(sample)].detach(), expected)
        edge_case = sample.new_tensor([[1, 2, 1, 0, module.item_count + 1, 3, 4, 5, 2]])
        weights, labels = module.intent_adjacency(edge_case, None)
        assert labels is None
        cases = verify_rows(edge_case, module.item_count, module.config['intent_window'], weights)
        assert cases['repeated_event_supports'] > 0
        results['padding_reserved_repeat_window_selfloop_no_future'] = cases
    graph.register_forward_hook(verify)
    return results
