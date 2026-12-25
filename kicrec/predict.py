"""Load an inference checkpoint and return unseen item IDs for a supplied prefix."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .data import load, synthetic
from .model import KICRec


def restore(path, sequences=None, catalog=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    info = saved["result"]
    if info["demo"]:
        if sequences or catalog:
            raise ValueError("A demo checkpoint uses the synthetic catalog")
        rows, graph = synthetic(info["domain"])
    else:
        if sequences is None or catalog is None:
            raise ValueError("Pass the training files in the original row order")
        rows, graph = load(sequences, catalog)
    digest = sha256(json.dumps([rows, graph], sort_keys=True).encode()).hexdigest()
    if digest != saved["input_sha256"]:
        raise ValueError("Input data differ from the checkpoint")
    model = KICRec(info["domain"], graph, rows, info["stage"])
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved["max_length"], len(rows)


@torch.no_grad()
def recommend(model, length, items, user_row, k):
    if not items or not 1 <= min(items) <= max(items) <= model.graph.item_count:
        raise ValueError("Provide a nonempty prefix of valid catalog IDs")
    if k < 1:
        raise ValueError("Use a positive number of recommendations")
    prefix = items[-length:]
    x = torch.tensor([[0] * (length - len(prefix)) + prefix])
    scores = model.rank_scores(x, torch.tensor([user_row]))[0]
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite candidate scores")
    scores[[0, -1, *items]] = -torch.inf
    order = torch.argsort(scores, descending=True, stable=True)
    return order[scores[order].isfinite()][:k].tolist()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sequences", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--items", type=int, nargs="+", required=True)
    parser.add_argument("--user-row", type=int, help="Zero-based row for Sports fold selection")
    parser.add_argument("-k", type=int, default=5)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    model, length, nusers = restore(opts.checkpoint, opts.sequences, opts.catalog)
    if model.scorer is not None and opts.user_row is None:
        parser.error("Supply --user-row for the Sports fold")
    user = opts.user_row if opts.user_row is not None else 0
    if not 0 <= user < nusers:
        parser.error("Invalid --user-row")
    print(json.dumps({"items": recommend(model, length, opts.items, user, opts.k)}))


if __name__ == "__main__":
    cli()
