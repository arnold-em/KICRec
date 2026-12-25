"""Train a reference model and evaluate test once at the best validation NDCG@20."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Prefixes, load, synthetic
from .model import KICRec, RECIPES
from .objectives import Denoiser, losses
from .prototypes import ReferencePool


def category_table(domain, catalog, nusers, device):
    if domain not in ("sports", "ml1m"):
        return None
    from intent_category_cl import IntentCategoryCL
    opts = dict(category_depth=None, category_jaccard_min=.5, mix=.5) if domain == "ml1m" else {}
    labels = IntentCategoryCL(catalog, list(range(nusers)), **opts).category_table
    return torch.as_tensor(labels, device=device, dtype=torch.float32)


def rank_metrics(ranks):
    ranks = torch.as_tensor(ranks, dtype=torch.float64)
    if not ranks.numel() or not torch.isfinite(ranks).all() or (ranks < 1).any():
        raise ValueError("Expected positive one-based ranks")
    result = {}
    for cutoff in (5, 20):
        hit = (ranks <= cutoff).double()
        result[f"HR@{cutoff}"] = float(hit.mean())
        result[f"NDCG@{cutoff}"] = float((hit / (1 + ranks).log2()).mean())
    return result


@torch.no_grad()
def evaluate(model, loader, device, *, correct=True):
    """Full catalog, all users, strict exclusion of seen items and reserved IDs."""
    model.eval()
    histories = loader.dataset.histories
    offset = 2 if loader.dataset.split == "valid" else 1
    ranks = []
    for users, ids, target in loader:
        scores = model.rank_scores(ids.to(device), users.to(device), correct=correct)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite scores")
        scores[:, [0, -1]] = -torch.inf
        # Exclude the entire consumed history, including items before the model window.
        seen = [histories[u][:-offset] for u in users.tolist()]
        row = [i for i, seq in enumerate(seen) for _ in seq]
        col = list(itertools.chain.from_iterable(seen))
        scores[row, col] = -torch.inf
        actual = scores.gather(1, target[:, None].to(device))
        # Lower catalog ID breaks exact ties deterministically.
        indices = torch.arange(scores.size(1), device=device)
        ahead = ((scores > actual) |
                 ((scores == actual) & (indices < target[:, None].to(device))))
        rank = torch.where(torch.isfinite(actual[:, 0]), ahead.sum(1) + 1, 21)
        ranks.extend(rank.cpu().tolist())
    return rank_metrics(ranks)


def run(opts):
    if opts.demo and (opts.sequences or opts.catalog or opts.semantic_bank):
        raise ValueError("Choose either --demo or local input paths")
    if not opts.demo and not (opts.sequences and opts.catalog):
        raise ValueError("Supply --sequences and --catalog, or use --demo")
    if opts.output and opts.output.exists():
        raise FileExistsError(f"Refusing to overwrite {opts.output}")
    if opts.epochs < 1 or opts.batch_size < 2:
        raise ValueError("Need at least one epoch and two records per batch")
    torch.manual_seed(opts.seed)
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    if opts.device == "cpu":
        torch.set_num_threads(opts.threads)
    domain = opts.domain
    histories, catalog = synthetic(domain) if opts.demo else load(opts.sequences, opts.catalog)
    fingerprint = sha256(json.dumps([histories, catalog], sort_keys=True).encode()).hexdigest()
    device = torch.device(opts.device)
    model = KICRec(domain, catalog, histories, opts.stage).to(device)
    recipe = model.recipe
    cluster_count = 4 if opts.demo else (opts.clusters or recipe.clusters)
    steps = 4 if opts.demo else recipe.steps
    batch_size = 8 if opts.demo else opts.batch_size
    length = 10 if opts.demo else 50
    denoiser = Denoiser(steps).to(device)
    optimizer = torch.optim.AdamW(itertools.chain(model.parameters(), denoiser.parameters()),
                                  lr=opts.lr, weight_decay=0.)
    categories = category_table(domain, catalog, len(histories), device)
    train, valid, test = (Prefixes(histories, split, length) for split in ("train", "valid", "test"))
    if len(train) < batch_size:
        raise ValueError("Use a batch size no larger than the number of training prefixes")
    bank_loader = DataLoader(train, batch_size=batch_size)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(valid, batch_size=batch_size)
    test_loader = DataLoader(test, batch_size=batch_size)
    pool = ReferencePool(model, cluster_count, semantic_bank=opts.semantic_bank,
                         demo=opts.demo, seed=opts.seed)
    best, best_state = -float("inf"), None
    print(json.dumps(dict(domain=domain, stage=opts.stage, demo=opts.demo, users=len(histories),
                          training_prefixes=len(train), clusters=cluster_count, diffusion_steps=steps)))
    for epoch in range(1, opts.epochs + 1):
        pool.refresh(model, bank_loader)
        model.train()
        running = torch.zeros(4, device=device)
        for users, ids, target in train_loader:
            users, ids, target = (x.to(device) for x in (users, ids, target))
            references = pool.sample(model, ids)
            optimizer.zero_grad(set_to_none=True)
            total, values = losses(model, denoiser, users, ids, target, references, categories)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite training loss")
            total.backward()
            optimizer.step()
            running += values
        val = evaluate(model, val_loader, device, correct=domain != "sports")
        report = dict(zip(("rec", "diff", "cl", "total"), (running / len(train_loader)).tolist()))
        print(json.dumps(dict(epoch=epoch, loss=report, validation=val)))
        if val["NDCG@20"] > best:
            best, best_epoch = val["NDCG@20"], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state, strict=True)
    metrics = evaluate(model, test_loader, device)
    result = dict(domain=domain, stage=opts.stage, demo=opts.demo,
                  validation_selected_epoch=best_epoch, validation_ndcg20=best, test=metrics)
    if model.scorer is not None:
        # Compare the same selected encoder with the fixed postprocessor disabled.
        result["test_before_correction"] = evaluate(model, test_loader, device, correct=False)
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        with opts.output.open("xb") as stream:
            torch.save(dict(result=result, model=best_state, seed=opts.seed, recipe=asdict(recipe),
                            input_sha256=fingerprint, max_length=length, clusters=cluster_count,
                            diffusion_steps=steps), stream)
    print(json.dumps(result))
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=RECIPES)
    parser.add_argument("--stage", choices=("gpe", "bir", "kicrec"), default="kicrec")
    parser.add_argument("--demo", action="store_true", help="Small synthetic smoke test")
    parser.add_argument("--sequences", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--semantic-bank", type=Path)
    parser.add_argument("--output", type=Path, help="New inference checkpoint path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=2022)
    run(parser.parse_args())


if __name__ == "__main__":
    cli()
