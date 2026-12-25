"""Reconstruct the staged comparison from anonymous paired rank counts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = dict(zip("BSTM", ("Beauty", "Sports", "Toys", "ML-1M")))
STAGES = ("Baseline", "GPE", "GPE + BIR", "KICRec")
METRICS = ("HR@5", "NDCG@5", "HR@20", "NDCG@20")
PAIRS = ((0, 1), (1, 2), (2, 3), (0, 3))


def verify_sources():
    manifest = json.loads((ROOT / "operator_sources.json").read_text())
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / "operators").rglob("*.py")}
    if files != set(manifest):
        raise ValueError("The operator inventory has changed.")
    for rel, record in manifest.items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"File differs from the archived release: {rel}")
    return len(files)


def scores(hist):
    """Bins are exact ranks 1 through 20 followed by one miss bin."""
    if hist.shape != (21,) or np.any(hist < 0) or hist.sum() <= 0:
        raise ValueError("Expected 21 nonnegative counts and at least one user.")
    return np.array([
        x / hist.sum() for k in (5, 20) for x in (
            hist[:k].sum(), hist[:k] @ (1 / np.log2(2 + np.arange(k)))
        )
    ])


def compute():
    with (ROOT / "results/stage_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    expected = {(r["dataset"], r["model"]): r for r in data}
    if len(expected) != len(data) or len(expected) != len(DOMAINS) * len(STAGES):
        raise ValueError("Expected one record per dataset and model.")
    tables = {}
    with np.load(ROOT / "results/rank_counts.npz", allow_pickle=False) as joint:
        keys = {f"{d}_{l}{r}" for d in DOMAINS for l, r in PAIRS}
        if set(joint.files) != keys or len(joint.files) != len(keys):
            raise ValueError("Unexpected matrix inventory")
        for code, name in DOMAINS.items():
            bins = {}
            for left, right in PAIRS:
                mat = joint[f"{code}_{left}{right}"]
                if mat.shape != (21, 21) or (mat < 0).any() or not np.issubdtype(mat.dtype, np.integer):
                    raise ValueError(f"Invalid paired counts for {name}")
                for ix, hist in ((left, mat.sum(axis=1)), (right, mat.sum(axis=0))):
                    np.testing.assert_array_equal(bins.setdefault(ix, hist), hist)
            values = np.stack([scores(bins[i]) for i in range(4)])
            for i, model in enumerate(STAGES):
                row = expected[name, model]
                if bins[i].sum() != int(row["n"]):
                    raise ValueError(f"User count mismatch for {name} / {model}")
                np.testing.assert_allclose(values[i], [float(row[k]) for k in METRICS], rtol=0, atol=1e-12)
            tables[name] = values
    return tables


def report():
    print(f"Verified {verify_sources()} source files.")
    results = compute()
    print(f"{'Dataset':<13} {'Step':<19}", " ".join(f"{m:>11}" for m in METRICS))
    for name, values in results.items():
        for (i, j), label in zip(PAIRS, ("Add GPE", "Add BIR", "Add KIC", "vs. Baseline")):
            change = 100 * (values[j] / values[i] - 1)
            print(f"{name:<13} {label:<19}", " ".join(f"{x:+10.4f}%" for x in change))
    steps = np.stack([v[3] > v[2] for v in results.values()])
    print(f"KICRec vs. GPE + BIR: {steps.sum()}/{steps.size} strict gains.")


if __name__ == "__main__":
    report()
