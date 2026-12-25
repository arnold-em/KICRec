"""Fixed, history-only category-guided sampling for the existing SSS records.

This is not a trainable gate or reinforcement learning. The only record field
read is ``history``; neither target identities nor future events are inspected.
Each supplied group is one training target. Every epoch selects exactly one
unique view per group, using an independent ``random.Random(seed)`` instance.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Mapping


CONFIG = {
    "version": "fixed-category-jsd-v1",
    "category_depth_including_root": 3,
    "minimum_effective_category_depth": 2,
    "max_history": 50,
    "recent_items": 5,
    "uniform_mixture": 0.2,
    "score_multiplier": 2.0,
    "shuffle_seed": 314159,
    "score": "2 * (1 - 2 * normalized_jsd) * log(view_length / longest_length)",
    "fallback": "uniform if longest length <= 5 or any history item has no effective category",
    "length_control": "mean category probabilities over unique targets with identical (L, ordered candidate lengths)",
}
MODES = ("category", "length_control", "shuffled_category")


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def category_profiles(graph, depth=3):
    """Return item -> sorted category tuple; each member receives mass 1/K.

    Paths are truncated to ``depth`` (default three), including the root. Prefix ancestors
    already represented by a deeper retained path are discarded. An independent
    shallow branch keeps its deepest path; the root alone is uninformative.
    With category_structure='flat_genres', single-component real genre labels
    are retained directly; no root or hierarchy is inferred. Padding/reserved
    rows never participate in the item-profile shuffle. ``depth=None`` is valid
    only for flat genres. Hierarchical profiles require integer depth >= 2;
    the optional parameter does not change the default SSS sampling rule.
    """
    if not isinstance(graph, Mapping):
        raise ValueError("graph must be a catalog_graph mapping")
    structure = graph.get("category_structure", "hierarchical_paths")
    if structure not in ("hierarchical_paths", "flat_genres"):
        raise ValueError("unsupported category_structure")
    flat = structure == "flat_genres"
    if depth is None:
        if not flat:
            raise ValueError("depth=None is only valid for flat genres")
    elif isinstance(depth, bool) or not isinstance(depth, int) or depth < (1 if flat else 2):
        raise ValueError("depth must be an integer >=2 for hierarchy or >=1 for flat genres")
    count = graph.get("item_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("graph.item_count must be a positive integer")
    categories = graph.get("item_categories")
    vocabulary = graph.get("category_vocabulary")
    if not isinstance(categories, (list, tuple)) or len(categories) <= count:
        raise ValueError("item_categories must contain rows 0 through item_count")
    if not isinstance(vocabulary, Mapping):
        raise ValueError("category_vocabulary must map paths to category IDs")
    inverse = {}
    for path, category_id in vocabulary.items():
        if not isinstance(path, str) or isinstance(category_id, bool) or not isinstance(category_id, int) or category_id < 1:
            raise ValueError("category vocabulary entries must be string paths and positive integer IDs")
        if category_id in inverse:
            raise ValueError("category vocabulary IDs must be unique")
        parts = tuple(piece.strip().casefold() for piece in path.split(">"))
        if any(not piece for piece in parts):
            raise ValueError("category paths must not contain empty components")
        if flat and (len(parts) != 1 or parts in inverse.values()):
            raise ValueError("flat genres must be unique single-component labels")
        inverse[category_id] = parts if flat else parts[:depth]
    reserved = set(graph.get("reserved_rows", (0, count + 1)))
    if any(i in reserved for i in range(1, count + 1)):
        raise ValueError("real item IDs must not overlap reserved rows")
    if flat and (len(categories) != count + 2 or reserved != {0, count + 1}
                 or categories[0] or categories[count + 1]):
        raise ValueError("flat genres require empty padding/reserved rows 0 and item_count+1")
    profiles = {}
    for item in range(1, count + 1):
        row = categories[item]
        if not isinstance(row, (list, tuple)):
            raise ValueError("each item_categories row must be a sequence")
        paths = set()
        for category_id in row:
            if isinstance(category_id, bool) or not isinstance(category_id, int) or category_id not in inverse:
                raise ValueError("item category ID is missing from category_vocabulary")
            path = inverse[category_id]
            if flat or len(path) >= 2:
                paths.add(path)
        leaves = [path for path in paths
                  if not any(len(other) > len(path) and other[:len(path)] == path for other in paths)]
        profiles[item] = tuple(" > ".join(path) for path in sorted(leaves))
    return profiles


def shuffled_profiles(profiles, seed=314159):
    """Permute entire profiles over real item IDs, preserving their multiset."""
    item_ids = sorted(profiles)
    values = [profiles[item] for item in item_ids]
    random.Random(seed).shuffle(values)
    return dict(zip(item_ids, values))


def _probability_distribution(values):
    if not isinstance(values, Mapping) or not values:
        raise ValueError("a nonempty distribution is required")
    clean = {}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("distribution masses must be finite and nonnegative")
        if value:
            clean[key] = float(value)
    total = math.fsum(clean.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("distribution must have positive finite total mass")
    return {key: value / total for key, value in clean.items()}


def normalized_jsd(left, right):
    """Base-two Jensen-Shannon divergence in [0, 1]; counts are normalized."""
    left, right = _probability_distribution(left), _probability_distribution(right)
    terms = []
    # Sorting ensures reproducibility across Python hash seeds for string labels.
    for key in sorted(set(left) | set(right)):
        p, q = left.get(key, 0.0), right.get(key, 0.0)
        midpoint = (p + q) / 2
        if p:
            terms.append(0.5 * p * math.log2(p / midpoint))
        if q:
            terms.append(0.5 * q * math.log2(q / midpoint))
    return min(1.0, max(0.0, math.fsum(terms)))


def history_distribution(history, profiles):
    """Average unit-normalized item profiles, never upweight multi-label items."""
    if not history or any(not profiles.get(item) for item in history):
        return None
    contributions = defaultdict(list)
    for item in history:
        profile = profiles[item]
        unit = 1.0 / len(profile)
        for category in profile:
            contributions[category].append(unit)
    return {category: math.fsum(values) / len(history)
            for category, values in sorted(contributions.items())}


def _drift(history, profiles):
    if len(history) <= 5:
        return None, "no_preceding_history"
    if any(not profiles.get(item) for item in history):
        return None, "missing_category_profile"
    prior = history_distribution(history[:-5], profiles)
    recent = history_distribution(history[-5:], profiles)
    return normalized_jsd(prior, recent), None


def view_probabilities(lengths, drift):
    """Fixed rule: low drift favors long views; high drift favors short views."""
    if not lengths or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > 50 for n in lengths):
        raise ValueError("candidate lengths must be positive integers <= 50")
    count = len(lengths)
    if drift is None:
        return tuple(1.0 / count for _ in lengths)
    if not isinstance(drift, (int, float)) or not math.isfinite(drift) or not 0 <= drift <= 1:
        raise ValueError("drift must be None or a finite value in [0, 1]")
    longest = max(lengths)
    scores = [2.0 * (1.0 - 2.0 * drift) * math.log(length / longest) for length in lengths]
    largest = max(scores)
    weights = [math.exp(score - largest) for score in scores]
    total = math.fsum(weights)
    return tuple(0.2 / count + 0.8 * weight / total for weight in weights)


@dataclass(frozen=True)
class GroupPlan:
    key: object
    indices: tuple[int, ...]
    lengths: tuple[int, ...]
    probabilities: tuple[float, ...]
    drift: float | None
    fallback_reason: str | None


class SamplingPlan:
    def __init__(self, groups, summary, sha256):
        self.groups = tuple(groups)
        self.sha256 = sha256
        self._summary = copy.deepcopy(summary)
        self._cdfs = []
        for group in self.groups:
            cumulative = []
            total = 0.0
            for probability in group.probabilities:
                total += probability
                cumulative.append(total)
            cumulative[-1] = 1.0  # rounding protection, not a probability change
            self._cdfs.append(tuple(cumulative))
        self._cdfs = tuple(self._cdfs)

    @property
    def summary(self):
        return copy.deepcopy(self._summary)

    def sample(self, seed, *, shuffle=True):
        """One CDF draw per target, optionally permuted with the same local RNG."""
        rng = random.Random(seed)
        indices = []
        for group, cdf in zip(self.groups, self._cdfs):
            draw = rng.random()
            chosen = group.indices[-1]
            for index, boundary in zip(group.indices, cdf):
                if draw < boundary:
                    chosen = index
                    break
            indices.append(chosen)
        if shuffle:
            rng.shuffle(indices)
        return indices


def _history(record):
    # Do not call asdict(), repr(record), or access any other record field.
    values = record["history"] if isinstance(record, Mapping) else record.history
    values = tuple(values[-50:])
    if not values or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in values):
        raise ValueError("history must contain positive integer item IDs, with no padding")
    return values


def _expected_lengths(groups):
    values = defaultdict(list)
    for group in groups:
        for length, probability in zip(group.lengths, group.probabilities):
            values[length].append(probability)
    return {str(length): math.fsum(probabilities) for length, probabilities in sorted(values.items())}


def build_plan(records, groups, graph, mode="category"):
    """Precompute a sampler from training records and existing SSS target groups.

    groups is a mapping key -> record indices. Candidates are ordered longest
    first and duplicate lengths retain their first record index, after checking
    all candidates are suffixes of the same longest visible history. The caller
    owns the train/validation/test split; only supply training-target groups.
    """
    if mode not in MODES:
        raise ValueError("mode must be one of " + ", ".join(MODES))
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must be a nonempty mapping of training targets to record indices")
    original_profiles = category_profiles(graph)
    profiles = shuffled_profiles(original_profiles) if mode == "shuffled_category" else original_profiles
    planned = []
    seen_indices = set()
    duplicates = 0
    history_hasher = hashlib.sha256()
    for key, indices in groups.items():
        # Keys identify training target positions, not their item labels.
        _digest(key)  # fail clearly on keys that cannot be represented in JSON
        candidates = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(records):
                raise ValueError("record index outside the provided records")
            if index in seen_indices:
                raise ValueError("record indices must not be repeated within or across target groups")
            seen_indices.add(index)
            candidates.append((index, _history(records[index])))
        if not candidates:
            raise ValueError("each target group needs at least one candidate")
        longest = max((history for _, history in candidates), key=len)
        unique = {}
        for index, history in candidates:
            if history != longest[-len(history):]:
                raise ValueError("all candidate histories in a group must end at the same event")
            if len(history) in unique:
                duplicates += 1
                continue
            unique[len(history)] = index
        lengths = tuple(sorted(unique, reverse=True))
        record_indices = tuple(unique[length] for length in lengths)
        drift, fallback = _drift(longest, profiles)
        probabilities = view_probabilities(lengths, drift)
        planned.append(GroupPlan(key, record_indices, lengths, probabilities, drift, fallback))
        history_hasher.update(json.dumps([key, longest], ensure_ascii=False, separators=(",", ":")).encode())
        history_hasher.update(b"\n")
    category_expected = _expected_lengths(planned)
    bins = defaultdict(list)
    for group in planned:
        bins[(group.lengths[0], group.lengths)].append(group.probabilities)
    if mode == "length_control":
        means = {key: tuple(math.fsum(p[i] for p in probabilities) / len(probabilities)
                            for i in range(len(key[1])))
                 for key, probabilities in bins.items()}
        # All targets in a bin get the same vector, including category fallbacks.
        planned = [replace(group, probabilities=means[(group.lengths[0], group.lengths)]) for group in planned]
    effective_expected = _expected_lengths(planned)
    original_hash = _digest(original_profiles)
    effective_hash = _digest(profiles)
    payload = {
        "configuration": CONFIG, "mode": mode,
        "original_profiles_sha256": original_hash,
        "effective_profiles_sha256": effective_hash,
        "training_histories_sha256": history_hasher.hexdigest(),
        "groups": [[g.key, g.indices, g.lengths, g.probabilities, g.drift, g.fallback_reason] for g in planned],
    }
    plan_hash = _digest(payload)
    drift_values = [group.drift for group in planned if group.drift is not None]
    summary = {
        "plan_sha256": plan_hash, "mode": mode, "configuration": copy.deepcopy(CONFIG),
        "record_count": len(records), "target_count": len(planned),
        "unique_candidate_count": sum(len(g.indices) for g in planned),
        "duplicate_views_removed": duplicates, "length_control_bin_count": len(bins),
        "feature_fallback_targets": sum(g.fallback_reason is not None for g in planned),
        "feature_fallback_reasons": dict(sorted(Counter(g.fallback_reason for g in planned if g.fallback_reason).items())),
        "fallback_scope": "category/shuffled use uniform per insufficient history; length_control averages those probabilities with its entire length bin",
        "drift_min": min(drift_values) if drift_values else None,
        "drift_max": max(drift_values) if drift_values else None,
        "drift_mean": math.fsum(drift_values) / len(drift_values) if drift_values else None,
        "catalog_items": len(profiles), "items_with_effective_category": sum(bool(p) for p in profiles.values()),
        "original_profiles_sha256": original_hash, "effective_profiles_sha256": effective_hash,
        "profile_multiset_preserved": Counter(profiles.values()) == Counter(original_profiles.values()),
        "training_histories_sha256": history_hasher.hexdigest(),
        "expected_selected_length_counts": effective_expected,
        "category_expected_selected_length_counts": category_expected,
        "length_control_expected_length_match": all(abs(effective_expected[k] - value) < 1e-8 for k, value in category_expected.items()) if mode == "length_control" else None,
        "max_probability_sum_error": max(abs(math.fsum(g.probabilities) - 1.0) for g in planned),
        "minimum_probability_floor_slack": min(p - 0.2 / len(g.indices) for g in planned for p in g.probabilities),
        "rng": "local random.Random(seed); one random() CDF draw per group, then optional local shuffle",
        "interpretation": "fixed-rule category proxy; length matching is in expectation, not exact per epoch; no trainable gate or RL",
    }
    return SamplingPlan(planned, summary, plan_hash)
