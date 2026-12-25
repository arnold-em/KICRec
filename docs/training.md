# Training and evaluation

The [portable implementation](../kicrec/) calls the released [dataset-specific operators](../operators/). Run commands at the repository root. For a local pipeline test, use `python -m kicrec.train toys --demo`. The synthetic example uses 12 users, 36 items, 4 centers, 4 diffusion steps and a maximum sequence length of 10. Its metrics have no benchmark interpretation.

## Prepare your data

Supply two UTF-8 files. Keep benchmark data outside the source tree or in the ignored `datasets/` folder. Item IDs in both files must refer to the same items.

1. Each nonempty line of `sequences.txt` starts with a unique user ID followed by at least four positive item IDs in chronological order. The last two events are reserved for validation and testing. Training uses all earlier next-item pairs.
2. In `catalog.json`, item IDs run from 1 to `item_count`. Include an empty row at index 0 for padding and at index `item_count + 1` for the reserved symbol. An item with no labels has an empty list. Category IDs are unique positive integers. Hierarchical catalog paths use `>` as the separator. For ML-1M set `category_structure` to `flat_genres` and supply single-level genre names.

A four-item illustration of the formats follows. Real training needs more prefixes than centers. The Sports score rule requires at least 12 items.

```text
u1 1 4 2 1 3
u2 4 3 1 2
```

```json
{
  "item_count": 4,
  "reserved_rows": [0, 5],
  "category_structure": "hierarchical_paths",
  "category_vocabulary": {"catalog > sets": 1, "catalog > parts": 2},
  "item_categories": [[], [1], [2], [1, 2], [], []]
}
```

On Beauty and Sports, the default semantic initialization derives label lists from the local catalog. To use a separate training bank add `--semantic-bank path/to/bank.json`. The file contains `item_count`, an array named `vocabulary` and an array named `rows` of length `item_count + 1`. Its first row is empty. Each other row is a sorted list of unique zero-based indices into the vocabulary. This is a separate index space from the catalog category IDs.

## Run a new experiment

```bash
python -m kicrec.train beauty --stage kicrec \
  --sequences datasets/beauty/sequences.txt \
  --catalog datasets/beauty/catalog.json \
  --epochs 100 --device cuda --output runs/beauty-main.pt
python -m kicrec.predict runs/beauty-main.pt \
  --sequences datasets/beauty/sequences.txt \
  --catalog datasets/beauty/catalog.json \
  --items 1 3 4 -k 5
```

Use `--device cpu` for a CPU run. The default is one training pass. The output is an inference checkpoint with the selected weights and prototypes. Loading it requires the same input records in the same order. On Sports pass `--user-row` with the zero-based row of the user in the data. This identifies the excluded fold for the category transition model.

For **GPE**, use `--stage gpe`. For **GPE + BIR**, use `--stage bir`. For **GPE + BIR + KIC**, use `--stage kicrec`. Keep the inputs, seed, budget and batch size fixed across a new comparison. The stage flag controls the prediction path. The reference-pool and diffusion objectives remain active. On Sports the KICRec command reports both the original and adjusted test scores of the same validation-selected encoder.

| Dataset | Layers | Dropout | Prototypes | Diffusion steps | Denoising weight | Contrastive weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Beauty | 2 | 0.5 | 32 | 50 | 1.0 | 0.2 |
| Sports | 2 | 0.5 | 256 | 200 | 1.0 | 0.4 |
| Toys | 2 | 0.5 | 1,024 | 200 | 0.2 | 0.2 |
| ML-1M | 3 | 0.1 | 1,024 | 50 | 1.0 | 0.2 |

The default seed is 2022. The model uses 64 dimensions, two attention heads, up to 50 past events, a local window of five prior events plus the current one, and a projected history coefficient of 0.1. AdamW uses a learning rate of 0.001, zero weight decay and batches of 256. The CLI accepts `--batch-size` and `--clusters` for smaller datasets.

## How to interpret the two outputs

**New training.** This runner fits raw L2 centers with PyTorch in place of the experimental GPU FAISS code. It uses a fresh training bank in stable prefix order with cumulative retrieval pools. Separate domain-specific operators implement history weighting, channel gates and score correction. The reference runner always evaluates every user, excludes consumed and reserved items before ranking, and resolves ties by smaller item ID. Validation NDCG@20 selects a single checkpoint, retaining the earliest tie. Exact training trajectories can differ with the clustering implementation, semantic bank, batch ordering and selection protocol.

**Archived comparison.** Run `python checks/reproduce.py`. It checks each original operator against [its recorded digest](../operator_sources.json), then reads 16 aggregate matrices from [rank_counts.npz](../results/rank_counts.npz). Each matrix has 21 rows and 21 columns. The first 20 indices are exact ranks and the last pools misses. The two marginals give rank counts before and after the indicated change. For a cutoff of k, HR is the fraction of users with rank at most k. NDCG discounts each hit of rank r by 1/log2(r+1) before averaging over all users.

The matrices use the intersection of evaluated users across the four stages for each dataset. This gives 22,363 users for Beauty, 35,598 for Sports, 19,412 for Toys, and 5,601 for ML-1M. Historical runs used their original selection and filtering rules, including zeroing previously seen scores and some incomplete final batches. [The selection file](../results/selection.csv) lists counts before matching. Checkpoint indices there document the archived choices and do not control new runs.
