# KICRec

**Knowledge-guided intent correction for sequential recommendation**

[中文说明](README.zh.md) · [Data format and training](docs/training.md) · [Experiment sources](operator_sources.json) · [Aggregate results](results/stage_scores.csv) · [Copyright and attribution](COPYRIGHT.md)

KICRec predicts the next item from a chronological sequence. Its first pass estimates intent at each position using only the preceding interactions and the current item. A second pass ranks candidates after incorporating a weighted local history. The two passes share their encoder.

The key distinction is between matching a user's current intent and deciding how much a particular interaction should influence the prediction. Two past events may match the same prototype. A shared category can provide evidence for giving those events different weights.

| Component | Computation |
| --- | --- |
| Gated prefix encoding (GPE) | A learned sigmoid gate scales each attention channel before the output projection. |
| Behavioral intent routing (BIR) | Prefixes with overlapping intent assignments contribute to the local history. The same item may receive different assignments on different visits. |
| Knowledge-guided intent correction (KIC) | Item categories refine history weights or candidate scores while the inferred intent assignments remain fixed. |

## Quick start

Run these commands from the repository root in a fresh Python environment. The CPU checks used Python 3.13.9, NumPy 2.3.5 and PyTorch 2.12.1.

```bash
python -m pip install -r requirements.txt
python -m kicrec.train beauty --demo --epochs 2 --output runs/beauty.pt
python -m kicrec.predict runs/beauty.pt --items 1 2 3 -k 5
python examples/inspect_variant.py toys
python checks/reproduce.py
python -m unittest discover -s tests -v
```

The demo trains on fictional sequences, selects a checkpoint by validation NDCG@20, and scores the held-out next items. The prediction command returns unseen item IDs. Choose a fresh output path each time. No network access or benchmark download is needed after installation.

## Supported datasets

Run one domain per Python process. The archived modules use local imports with the same filenames.

| Dataset | CLI name | Layers | Prototypes | How KIC uses catalog evidence |
| --- | --- | ---: | ---: | --- |
| Beauty | [beauty](operators/beauty) | 2 | 32 | Reweight matching events before mixing. Retain at least 90% of the total eligible past weight. |
| Sports | [sports](operators/sports) | 2 | 256 | Combine short and long category forecasts to adjust candidate scores from the same frozen encoder. |
| Toys | [toys](operators/toys) | 2 | 1,024 | Limit the decrease for a single eligible event and redistribute weight between multiple matches using context similarity. |
| ML-1M | [ml1m](operators/ml1m) | 3 | 1,024 | Use shared genres to redistribute past weight while keeping the current weight fixed. |

## What each command verifies

- [Training](kicrec/train.py) implements a portable PyTorch training and evaluation path. It includes next-item prediction, conditional denoising, contrastive learning and train-only intent prototypes. Use `--stage gpe`, `--stage bir` or `--stage kicrec` for a cumulative comparison. [The training guide](docs/training.md) describes historical and portable protocol differences.
- [Operator inspection](examples/inspect_variant.py) runs a controlled example with known synthetic inputs. It checks causal masking, normalized weights and gradients. For Sports, inspect the change in scores.
- [Result checks](checks/reproduce.py) verify the 30 archived source files against their SHA-256 digests and reconstruct 16 rows of four metrics from anonymous paired rank counts. These values come from archived runs. A fresh demo generates different values.

The four recorded stages are Baseline (a local InDiRec reproduction), GPE, GPE + BIR and KICRec. The [selection record](results/selection.csv) identifies each run. The historical runs used one seed and different training budgets. Some choices on Beauty and Toys used test performance. The portable runner selects checkpoints on validation data.

## Acknowledgments

The training objective builds on Qu and Nobuhara's [InDiRec](https://github.com/qyp9909/InDiRec), [SIGIR 2025](https://doi.org/10.1145/3726302.3730010). The gate adapts the [G1 attention connection](https://github.com/qiuzh20/gated_attention). The archived files preserve their original attribution.

This distribution omits user-level logs, raw benchmark data, trained weights, server credentials and machine-specific job launchers.

## Copyright and attribution

Copyright © 2026 Hengtong Chang and the KICRec contributors. All rights reserved.

[Copyright and attribution](COPYRIGHT.md)
