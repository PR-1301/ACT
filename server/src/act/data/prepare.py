"""Prepare deduplicated, leakage-checked ACT BIO JSONL splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from act.data.converters import (
    compute_dataset_stats,
    convert_cord_dataset,
    convert_sroie_dataset,
)
from act.data.samples import (
    TrainingSample,
    save_samples_jsonl,
    validate_samples_against_schema,
)
from act.data.split import (
    check_no_leakage,
    sanitize_presplit_datasets,
    split_samples,
)
from act.schemas.labels import DEFAULT_LABELS_PATH, load_label_schema

DEFAULT_DATASETS_ROOT = Path(__file__).resolve().parents[2] / "datasets"
DEFAULT_OUTPUT_DIR = DEFAULT_DATASETS_ROOT / "processed"


def prepare_processed_datasets(
    *,
    datasets_root: Path | str = DEFAULT_DATASETS_ROOT,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    labels_path: Path | str = DEFAULT_LABELS_PATH,
    sroie_val_ratio: float = 0.1,
    seed: int = 42,
    include_sroie: bool = True,
    include_cord: bool = True,
) -> dict[str, Any]:
    """Convert local SROIE2019 and CORD-1000 datasets into clean BIO JSONL splits.

    - Respects official ``test`` splits and deduplicates by SHA-256 content hash
      with ``keep_priority=("test", "val", "train")`` so held-out test sets stay
      free of training duplicates.
    - Carves a deterministic validation split from SROIE2019 ``train`` (since
      SROIE2019 ships only ``train`` and ``test``) after content-level grouping.
    - Preserves ``server/configs/labels.json`` v1.0.0 unchanged.
    """
    if not include_sroie and not include_cord:
        raise ValueError("At least one of include_sroie or include_cord must be True.")

    ds_root = Path(datasets_root)
    out_dir = Path(output_dir)
    label_schema = load_label_schema(labels_path)

    combined: dict[str, list[TrainingSample]] = {"train": [], "val": [], "test": []}
    raw_leakage: dict[str, Any] = {}

    if include_sroie:
        sroie_splits = convert_sroie_dataset(
            ds_root / "SROIE2019",
            splits=("train", "test"),
            label_schema=label_schema,
            root_for_relpath=ds_root,
        )
        raw_leakage["sroie2019_raw"] = check_no_leakage(sroie_splits).to_dict()
        # Clean official train/test BEFORE carving val from train.
        cleaned_sroie, dropped_sroie = sanitize_presplit_datasets(
            sroie_splits, keep_priority=("test", "train")
        )
        raw_leakage["sroie2019_dropped_duplicates"] = {
            k: len(v) for k, v in dropped_sroie.items()
        }
        train_ratio = 1.0 - sroie_val_ratio
        sroie_train_val = split_samples(
            cleaned_sroie["train"],
            train_ratio=train_ratio,
            val_ratio=sroie_val_ratio,
            test_ratio=0.0,
            seed=seed,
            deduplicate=True,
        )
        combined["train"].extend(sroie_train_val["train"])
        combined["val"].extend(sroie_train_val["val"])
        combined["test"].extend(cleaned_sroie["test"])

    if include_cord:
        cord_splits = convert_cord_dataset(
            ds_root / "cord-1000",
            splits=("train", "dev", "test"),
            label_schema=label_schema,
            root_for_relpath=ds_root,
        )
        mapped_cord = {
            "train": cord_splits["train"],
            "val": cord_splits["dev"],
            "test": cord_splits["test"],
        }
        raw_leakage["cord_1000_raw"] = check_no_leakage(mapped_cord).to_dict()
        cleaned_cord, dropped_cord = sanitize_presplit_datasets(
            mapped_cord, keep_priority=("test", "val", "train")
        )
        raw_leakage["cord_1000_dropped_duplicates"] = {
            k: len(v) for k, v in dropped_cord.items()
        }
        for name in ("train", "val", "test"):
            combined[name].extend(cleaned_cord[name])

    # Final global cross-split deduplication and hard leakage assertion.
    combined, global_dropped = sanitize_presplit_datasets(
        combined, keep_priority=("test", "val", "train")
    )
    final_leakage = check_no_leakage(combined, raise_on_leakage=True)

    for split_name, samples in combined.items():
        validate_samples_against_schema(samples, label_schema)
        save_samples_jsonl(samples, out_dir / split_name / "samples.jsonl")

    manifest: dict[str, Any] = {
        "labels_version": label_schema.version,
        "num_labels": label_schema.num_labels,
        "num_entity_types": len(label_schema.entity_types),
        "images_root": str(ds_root),
        "seed": seed,
        "sroie_val_ratio": sroie_val_ratio,
        "source_caveats": [
            "SROIE2019 and CORD-1000 are retail receipts, not utility/fuel/freight/waste invoices.",
            "SROIE2019 labels are aligned from document-level entities to box tokens; unmatched entities are recorded per sample.",
            "CORD-1000 is_key=1 caption tokens are tagged O so only entity value tokens are supervised.",
            "server/configs/labels.json v1.0.0 is frozen at 57 entity types / 115 labels (REFRIGERANT_* and STEAM_UNIT deferred).",
        ],
        "raw_checks": raw_leakage,
        "global_dropped_duplicates": {k: len(v) for k, v in global_dropped.items()},
        "final_leakage_report": final_leakage.to_dict(),
        "splits": {
            split_name: compute_dataset_stats(samples)
            for split_name, samples in combined.items()
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SROIE2019 and CORD-1000 into deduplicated ACT BIO JSONL splits."
    )
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--labels-path", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--sroie-val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sroie", action="store_true")
    parser.add_argument("--skip-cord", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = prepare_processed_datasets(
        datasets_root=args.datasets_root,
        output_dir=args.output_dir,
        labels_path=args.labels_path,
        sroie_val_ratio=args.sroie_val_ratio,
        seed=args.seed,
        include_sroie=not args.skip_sroie,
        include_cord=not args.skip_cord,
    )
    print(json.dumps(manifest["splits"], indent=2))
    print("Leakage detected:", manifest["final_leakage_report"]["has_leakage"])


if __name__ == "__main__":
    main()
