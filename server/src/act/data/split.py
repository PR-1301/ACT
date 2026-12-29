"""Document-level splitting, deduplication, and data leakage checks."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from act.data.samples import TrainingSample


class LeakageError(ValueError):
    """Raised when document ID or image content leaks across dataset splits."""


@dataclass(frozen=True)
class LeakageReport:
    """Summary of cross-split and within-split duplicate checks."""

    overlapping_document_ids: dict[str, list[str]] = field(default_factory=dict)
    overlapping_image_hashes: dict[str, list[str]] = field(default_factory=dict)
    internal_duplicate_hashes: dict[str, int] = field(default_factory=dict)

    @property
    def has_leakage(self) -> bool:
        """Return True if any document ID or image hash appears in multiple splits."""
        return bool(self.overlapping_document_ids or self.overlapping_image_hashes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_leakage": self.has_leakage,
            "overlapping_document_ids": self.overlapping_document_ids,
            "overlapping_image_hashes": self.overlapping_image_hashes,
            "internal_duplicate_hashes": self.internal_duplicate_hashes,
        }


def check_no_leakage(
    splits: Mapping[str, Sequence[TrainingSample]],
    *,
    raise_on_leakage: bool = False,
) -> LeakageReport:
    """Inspect splits for cross-split document ID and image SHA-256 leakage."""
    doc_id_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    internal_dupes: dict[str, int] = {}

    for split_name, samples in splits.items():
        seen_hashes: Counter[str] = Counter()
        for sample in samples:
            doc_id_to_splits[sample.document_id].add(split_name)
            if sample.image_sha256:
                hash_to_splits[sample.image_sha256].add(split_name)
                seen_hashes[sample.image_sha256] += 1
        dupe_count = sum(count - 1 for count in seen_hashes.values() if count > 1)
        if dupe_count > 0:
            internal_dupes[split_name] = dupe_count

    overlapping_ids = {
        doc_id: sorted(names)
        for doc_id, names in sorted(doc_id_to_splits.items())
        if len(names) > 1
    }
    overlapping_hashes = {
        digest: sorted(names)
        for digest, names in sorted(hash_to_splits.items())
        if len(names) > 1
    }

    report = LeakageReport(
        overlapping_document_ids=overlapping_ids,
        overlapping_image_hashes=overlapping_hashes,
        internal_duplicate_hashes=internal_dupes,
    )
    if raise_on_leakage and report.has_leakage:
        raise LeakageError(
            f"Data leakage detected across splits: "
            f"{len(overlapping_ids)} overlapping document_ids, "
            f"{len(overlapping_hashes)} overlapping image hashes."
        )
    return report


def deduplicate_samples(
    samples: Sequence[TrainingSample],
) -> tuple[list[TrainingSample], list[str]]:
    """Deduplicate samples by image SHA-256 (or document_id when hash is missing)."""
    kept: list[TrainingSample] = []
    dropped_ids: list[str] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    for sample in samples:
        if sample.document_id in seen_ids:
            dropped_ids.append(sample.document_id)
            continue
        if sample.image_sha256 and sample.image_sha256 in seen_hashes:
            dropped_ids.append(sample.document_id)
            continue
        seen_ids.add(sample.document_id)
        if sample.image_sha256:
            seen_hashes.add(sample.image_sha256)
        kept.append(sample)

    return kept, dropped_ids


def sanitize_presplit_datasets(
    splits: Mapping[str, Sequence[TrainingSample]],
    *,
    keep_priority: Sequence[str] = ("test", "val", "train"),
) -> tuple[dict[str, list[TrainingSample]], dict[str, list[str]]]:
    """Remove duplicate documents across and within pre-defined splits.

    Splits listed earlier in ``keep_priority`` retain duplicate documents so
    held-out evaluation splits remain intact and uncontaminated.
    """
    ordered_names = [name for name in keep_priority if name in splits]
    ordered_names.extend(name for name in splits if name not in ordered_names)

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    cleaned: dict[str, list[TrainingSample]] = {}
    dropped: dict[str, list[str]] = {}

    for split_name in ordered_names:
        kept_list: list[TrainingSample] = []
        dropped_list: list[str] = []
        for sample in splits[split_name]:
            is_dup_id = sample.document_id in seen_ids
            is_dup_hash = bool(sample.image_sha256 and sample.image_sha256 in seen_hashes)
            if is_dup_id or is_dup_hash:
                dropped_list.append(sample.document_id)
                continue
            seen_ids.add(sample.document_id)
            if sample.image_sha256:
                seen_hashes.add(sample.image_sha256)
            kept_list.append(sample)
        cleaned[split_name] = kept_list
        dropped[split_name] = dropped_list

    # Preserve original key ordering from caller.
    result_cleaned = {name: cleaned[name] for name in splits}
    result_dropped = {name: dropped[name] for name in splits}
    return result_cleaned, result_dropped


def split_samples(
    samples: Sequence[TrainingSample],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    deduplicate: bool = True,
) -> dict[str, list[TrainingSample]]:
    """Deterministically split samples at the document/content level without leakage."""
    for name, value in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.6f} "
            f"({train_ratio}, {val_ratio}, {test_ratio})."
        )

    working = deduplicate_samples(samples)[0] if deduplicate else list(samples)
    if not working:
        return {"train": [], "val": [], "test": []}

    # Group by content hash when available so duplicate images never cross splits.
    groups: dict[str, list[TrainingSample]] = defaultdict(list)
    for sample in working:
        key = sample.image_sha256 if sample.image_sha256 else f"id:{sample.document_id}"
        groups[key].append(sample)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    n_train = round(n_groups * train_ratio)
    n_val = round(n_groups * val_ratio)
    if n_train + n_val > n_groups:
        n_val = max(0, n_groups - n_train)

    train_keys = group_keys[:n_train]
    val_keys = group_keys[n_train : n_train + n_val]
    test_keys = group_keys[n_train + n_val :]

    splits = {
        "train": [s for key in train_keys for s in groups[key]],
        "val": [s for key in val_keys for s in groups[key]],
        "test": [s for key in test_keys for s in groups[key]],
    }
    check_no_leakage(splits, raise_on_leakage=True)
    return splits
