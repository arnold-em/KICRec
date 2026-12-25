"""Chronological leave-two-out splitting and train-only category statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load(sequences, catalog):
    """One chronological row per user. The first field is the user ID."""
    graph = json.loads(Path(catalog).read_text(encoding="utf-8-sig"))
    if type(graph.get("item_count")) is not int or graph["item_count"] < 1:
        raise ValueError("Specify a positive item_count in catalog.json")
    users, histories = set(), []
    with Path(sequences).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            user, *values = raw.split()
            if user in users or len(values) < 4:
                raise ValueError(f"Row {line}: expected a unique user and at least four items")
            users.add(user)
            items = list(map(int, values))
            if min(items) < 1 or max(items) > graph["item_count"]:
                raise ValueError(f"Row {line}: out-of-catalog or reserved item")
            histories.append(items)
    if not histories:
        raise ValueError("No user sequences")
    return histories, graph


def synthetic(domain):
    """A deterministic fictional catalog. No public benchmark records are used."""
    genres = [f"group_{j}" for j in range(5)]
    if domain != "ml1m":
        genres = ["catalog > " + key for key in genres]
    n = 36
    graph = {
        "item_count": n,
        "item_categories": [[], *[[1 + (i - 1) % 5] for i in range(1, n + 1)], []],
        "category_vocabulary": dict(zip(genres, range(1, 6))),
        "category_structure": "flat_genres" if domain == "ml1m" else "hierarchical_paths",
        "reserved_rows": [0, n + 1],
    }
    rng = np.random.default_rng(2022)
    rows = [rng.choice(np.arange(1, n + 1), size=9, replace=False).tolist()
            for _ in range(12)]
    return rows, graph


class Prefixes(Dataset):
    """Lazy expansion keeps at most one pair of integers per training prefix."""

    def __init__(self, histories, split, length=50):
        if split not in ("train", "valid", "test") or not 1 <= length <= 50:
            raise ValueError("Expected train, valid or test and a length between 1 and 50")
        self.histories, self.length, self.split = histories, length, split
        self.rows = []
        for u, row in enumerate(histories):
            if len(row) < 4:
                raise ValueError("Each row needs two training items and two holdouts")
            if split == "train":
                self.rows.extend((u, stop) for stop in range(1, len(row) - 2))
            else:
                self.rows.append((u, len(row) - (2 if split == "valid" else 1)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        u, stop = self.rows[index]
        row = self.histories[u]
        context = row[max(0, stop - self.length):stop]
        return u, torch.tensor([0] * (self.length - len(context)) + context), row[stop]


def memberships(graph):
    """Map each catalog item to the direct label columns used for its history."""
    items, cats = graph.p_indices.detach().cpu().numpy()
    rows = [set() for _ in range(graph.item_size)]
    for item, label in zip(items, cats):
        rows[item].add(int(label))
    return [tuple(sorted(r)) for r in rows]


def sports_assets(graph, histories):
    """Estimate three user-disjoint kernels from training events, never the holdouts.

    Each row of V is uniform over the terminal labels of a distinct profile.
    For each held-out fold, sum lagged profile pairs on the other two folds
    and project the aggregate into label space, avoiding per-event dense arrays.
    """
    profiles = memberships(graph)
    keys = sorted(set(profiles))
    lookup = {r: i for i, r in enumerate(keys)}
    labels = np.array([lookup[r] for r in profiles], dtype=np.int64)
    active = sorted({c for row in keys for c in row})
    if not active or len(histories) < 3:
        raise ValueError("Sports needs category labels and at least three users")
    columns = {label: i for i, label in enumerate(active)}
    v = np.zeros((len(keys), len(active)), dtype=np.float64)
    for i, row in enumerate(keys):
        if row:
            v[i, [columns[label] for label in row]] = 1 / len(row)

    rng = np.random.default_rng(20261123)
    folds = np.empty(len(histories), dtype=np.int64)
    folds[rng.permutation(len(folds))] = np.arange(len(folds)) % 3
    totals, matrices = [], []
    for fold in range(3):
        count = np.zeros(len(v))
        pairs = np.zeros((len(v), len(v)))
        for u in np.flatnonzero(folds == fold):
            ids = labels[histories[u][:-2]]
            np.add.at(count, ids, 1.0)
            for lag in range(1, min(6, len(ids))):
                np.add.at(pairs, (ids[:-lag], ids[lag:]), 1.0 / lag)
        totals.append(count @ v)
        matrices.append(v.T @ pairs @ v)
    forecast, priors = [], []
    for f in range(3):
        prior = 1.0 + sum(totals[j] for j in range(3) if j != f)
        prior /= prior.sum()
        c = sum(matrices[j] for j in range(3) if j != f)
        prob = (c + 32 * prior) / (c.sum(axis=1, keepdims=True) + 32)
        forecast.append(v @ prob)
        priors.append(prior)
    return dict(labels=labels, membership=v.astype("f"), folds=folds,
                forecast=np.asarray(forecast, dtype="f"), prior=np.asarray(priors, dtype="f"))
