"""Single-command faculty demo runner: OCR -> LayoutLMv3 -> Extraction -> Validation.

Automatically picks a previously unseen held-out test image on every run,
persists used-image history under ``server/outputs/demo/used_images.json``,
saves standardized JSON outputs, and renders an annotated receipt image with
predicted bounding boxes and field labels.

Usage (from repo root):
    server/.venv/bin/python -m act.demo
    server/.venv/bin/python -m act.demo --source sroie
    server/.venv/bin/python -m act.demo --image server/src/datasets/fuel_bill/receipt_001.png
    server/.venv/bin/python -m act.demo --reset-history
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from act.data.samples import load_samples_jsonl
from act.data_validation import ValidatedDocumentResult, validate_extraction_result
from act.document_processing import SUPPORTED_EXTENSIONS, load_document
from act.information_extraction import (
    extract_from_ocr_and_model,
    save_extraction_result,
)
from act.layoutlmv3 import LayoutLMv3Predictor
from act.ocr import OCRConfig, PaddleOCREngine, save_ocr_result
from act.preprocessing import PreprocessConfig
from act.schemas.extraction import ExtractedField, ExtractionResult

DemoSource = Literal["both", "sroie", "cord", "fuel_bill"]

SERVER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_DIR = SERVER_ROOT / "models" / "layoutlmv3-act" / "best"
DEFAULT_DATASETS_ROOT = SERVER_ROOT / "src" / "datasets"
DEFAULT_TEST_SAMPLES_PATH = DEFAULT_DATASETS_ROOT / "processed" / "test" / "samples.jsonl"
DEFAULT_OUTPUT_DIR = SERVER_ROOT / "outputs" / "demo"
HISTORY_FILENAME = "used_images.json"

_FIELD_COLORS: dict[str, tuple[int, int, int]] = {
    "supplier_name": (0, 128, 128),
    "supplier_address": (30, 100, 180),
    "invoice_number": (210, 120, 0),
    "invoice_date": (210, 90, 0),
    "billing_period_start": (200, 110, 30),
    "billing_period_end": (200, 110, 30),
    "subtotal": (34, 139, 34),
    "tax_amount": (180, 140, 0),
    "total_amount": (200, 30, 60),
    "currency": (60, 140, 80),
    "line_item_description": (120, 60, 180),
    "line_item_quantity": (90, 80, 200),
    "line_item_unit": (110, 90, 200),
    "line_item_unit_price": (140, 60, 160),
    "line_item_amount": (160, 40, 130),
}
_DEFAULT_COLOR: tuple[int, int, int] = (0, 110, 190)


class DemoError(Exception):
    """Raised when demo inputs cannot be found or the unseen image pool is exhausted."""


@dataclass(frozen=True)
class DemoCandidate:
    """Selectable input document for the demo runner."""

    document_id: str
    source: str
    image_path: Path
    relative_key: str
    image_sha256: str | None = None
    ground_truth: dict[str, Any] | None = None


@dataclass(frozen=True)
class DemoRunArtifacts:
    """Paths and results emitted by a single demo execution."""

    candidate: DemoCandidate
    run_dir: Path
    ocr_json_path: Path
    extraction_json_path: Path
    validation_json_path: Path
    annotated_image_paths: list[Path]
    ocr_elapsed_sec: float
    model_elapsed_sec: float
    validation_elapsed_sec: float
    ocr_word_count: int
    extraction: ExtractionResult
    validation: ValidatedDocumentResult
    used_count: int
    pool_size: int


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "document"


def _compute_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_history(history_path: Path) -> list[dict[str, Any]]:
    if not history_path.is_file():
        return []
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("used"), list):
        return list(payload["used"])
    return []


def _save_history(history_path: Path, entries: list[dict[str, Any]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(entries),
        "used": entries,
    }
    history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def reset_used_history(output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> Path:
    """Clear the persisted demo used-image history."""
    history_path = Path(output_dir) / HISTORY_FILENAME
    _save_history(history_path, [])
    return history_path


def _collect_dir_candidates(
    directory: Path,
    *,
    source: str,
    datasets_root: Path,
) -> list[DemoCandidate]:
    if not directory.is_dir():
        return []
    candidates: list[DemoCandidate] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            rel = path.resolve().relative_to(datasets_root.resolve()).as_posix()
        except ValueError:
            rel = path.resolve().as_posix()
        candidates.append(
            DemoCandidate(
                document_id=f"{source}:{path.stem}",
                source=source,
                image_path=path.resolve(),
                relative_key=rel,
            )
        )
    return candidates


def list_demo_candidates(
    *,
    source: DemoSource = "both",
    datasets_root: Path | str = DEFAULT_DATASETS_ROOT,
    test_samples_path: Path | str = DEFAULT_TEST_SAMPLES_PATH,
) -> list[DemoCandidate]:
    """Build the ordered candidate pool for the requested source."""
    ds_root = Path(datasets_root)
    if source == "fuel_bill":
        candidates = _collect_dir_candidates(
            ds_root / "fuel_bill", source="fuel_bill", datasets_root=ds_root
        )
        if not candidates:
            raise DemoError(f"No supported images found in {ds_root / 'fuel_bill'}.")
        return candidates

    allowed_datasets = {
        "both": {"sroie2019", "cord-1000"},
        "sroie": {"sroie2019"},
        "cord": {"cord-1000"},
    }[source]

    samples_file = Path(test_samples_path)
    if samples_file.is_file():
        samples = load_samples_jsonl(samples_file)
        candidates: list[DemoCandidate] = []
        for sample in samples:
            if sample.source_dataset not in allowed_datasets:
                continue
            img_path = Path(sample.image_path)
            if not img_path.is_absolute():
                img_path = ds_root / img_path
            if not img_path.is_file():
                continue
            raw_gt = sample.metadata.get("raw_entities")
            gt = raw_gt if isinstance(raw_gt, dict) else None
            candidates.append(
                DemoCandidate(
                    document_id=sample.document_id,
                    source=sample.source_dataset,
                    image_path=img_path.resolve(),
                    relative_key=sample.image_path.replace("\\", "/"),
                    image_sha256=sample.image_sha256,
                    ground_truth=gt,
                )
            )
        if candidates:
            return candidates

    # Fallback: scan held-out test image folders directly.
    fallback: list[DemoCandidate] = []
    if "sroie2019" in allowed_datasets:
        fallback.extend(
            _collect_dir_candidates(
                ds_root / "SROIE2019" / "test" / "img",
                source="sroie2019",
                datasets_root=ds_root,
            )
        )
    if "cord-1000" in allowed_datasets:
        fallback.extend(
            _collect_dir_candidates(
                ds_root / "cord-1000" / "CORD" / "CORD" / "test" / "image",
                source="cord-1000",
                datasets_root=ds_root,
            )
        )
    if not fallback:
        raise DemoError(
            f"No test candidate images found for source='{source}' under {ds_root}."
        )
    return fallback


def select_next_image(
    *,
    source: DemoSource = "both",
    datasets_root: Path | str = DEFAULT_DATASETS_ROOT,
    test_samples_path: Path | str = DEFAULT_TEST_SAMPLES_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    seed: int | None = None,
) -> tuple[DemoCandidate, int, int]:
    """Select an unused image from the candidate pool without repeating past runs.

    Returns ``(candidate, used_count_before_this_run, pool_size)``.
    """
    candidates = list_demo_candidates(
        source=source,
        datasets_root=datasets_root,
        test_samples_path=test_samples_path,
    )
    history = _load_history(Path(output_dir) / HISTORY_FILENAME)
    used_keys = {entry.get("relative_key") for entry in history if entry.get("relative_key")}
    used_hashes = {entry.get("image_sha256") for entry in history if entry.get("image_sha256")}

    unused = [
        item
        for item in candidates
        if item.relative_key not in used_keys
        and (item.image_sha256 is None or item.image_sha256 not in used_hashes)
    ]
    if not unused:
        raise DemoError(
            f"All {len(candidates)} candidate images for source='{source}' have already "
            "been used. Run with --reset-history to start a fresh cycle."
        )

    rng = random.Random(seed)
    chosen = rng.choice(unused)
    used_in_pool = len(candidates) - len(unused)
    return chosen, used_in_pool, len(candidates)


def _record_used_image(
    history_path: Path,
    candidate: DemoCandidate,
    run_dir: Path,
) -> None:
    history = _load_history(history_path)
    sha256 = candidate.image_sha256 or _compute_file_sha256(candidate.image_path)
    history.append(
        {
            "document_id": candidate.document_id,
            "source": candidate.source,
            "relative_key": candidate.relative_key,
            "image_sha256": sha256,
            "run_dir": str(run_dir),
            "used_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    _save_history(history_path, history)


def _draw_field_boxes(image: Image.Image, fields: list[ExtractedField]) -> Image.Image:
    """Draw color-coded bounding boxes and readable field labels onto a copy of image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    width, height = canvas.size

    for field in fields:
        if field.bbox is None:
            continue
        color = _FIELD_COLORS.get(field.field_name, _DEFAULT_COLOR)
        x0 = max(0, min(width - 1, field.bbox.x0))
        y0 = max(0, min(height - 1, field.bbox.y0))
        x1 = max(x0 + 1, min(width, field.bbox.x1))
        y1 = max(y0 + 1, min(height, field.bbox.y1))

        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        conf_text = f" {field.confidence:.2f}" if field.confidence is not None else ""
        label = f"{field.field_name}{conf_text}"
        text_box = draw.textbbox((0, 0), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        pad = 2
        tag_w = text_w + 2 * pad
        tag_h = text_h + 2 * pad

        tx0 = max(0, min(x0, max(0, width - tag_w)))
        if y0 >= tag_h + 2:
            ty0 = y0 - tag_h - 1
        elif y1 + tag_h + 2 <= height:
            ty0 = y1 + 1
        else:
            ty0 = max(0, min(y0, height - tag_h))

        draw.rectangle([tx0, ty0, tx0 + tag_w, ty0 + tag_h], fill=color)
        draw.text((tx0 + pad, ty0 + pad), label, fill=(255, 255, 255), font=font)

    return canvas


def render_annotated_image(
    image: Image.Image,
    extraction: ExtractionResult,
    output_path: Path | str,
    *,
    page_number: int = 1,
) -> Path:
    """Save an annotated PNG visualizing extracted field boxes for one page."""
    page_fields = [
        field
        for field in extraction.raw_fields
        if field.bbox is not None and (field.page_number or 1) == page_number
    ]
    annotated = _draw_field_boxes(image, page_fields)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(dest, format="PNG")
    return dest


def run_demo(
    *,
    source: DemoSource = "both",
    image_path: Path | str | None = None,
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    datasets_root: Path | str = DEFAULT_DATASETS_ROOT,
    test_samples_path: Path | str = DEFAULT_TEST_SAMPLES_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    det_limit_side_len: int | None = 960,
    enhance_contrast: bool = False,
    seed: int | None = None,
    ocr_engine: PaddleOCREngine | None = None,
    predictor: LayoutLMv3Predictor | None = None,
) -> DemoRunArtifacts:
    """Run the full OCR -> LayoutLMv3 -> Extraction -> Validation demo pipeline."""
    out_root = Path(output_dir)
    history_path = out_root / HISTORY_FILENAME

    track_history = image_path is None
    if image_path is not None:
        resolved = Path(image_path).resolve()
        candidate = DemoCandidate(
            document_id=f"explicit:{resolved.stem}",
            source="explicit",
            image_path=resolved,
            relative_key=resolved.as_posix(),
            image_sha256=_compute_file_sha256(resolved) if resolved.is_file() else None,
        )
        used_before, pool_size = 0, 1
    else:
        candidate, used_before, pool_size = select_next_image(
            source=source,
            datasets_root=datasets_root,
            test_samples_path=test_samples_path,
            output_dir=out_root,
            seed=seed,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / f"{timestamp}_{_safe_slug(candidate.document_id)}"
    suffix_idx = 1
    while run_dir.exists():
        run_dir = out_root / f"{timestamp}_{suffix_idx}_{_safe_slug(candidate.document_id)}"
        suffix_idx += 1
    run_dir.mkdir(parents=True, exist_ok=True)

    preprocess_cfg = PreprocessConfig(enhance_contrast=True) if enhance_contrast else None
    active_ocr = ocr_engine or PaddleOCREngine(
        OCRConfig(
            lang="en",
            use_angle_cls=True,
            use_gpu=False,
            enable_mkldnn=False,
            min_confidence=0.0,
            det_limit_side_len=det_limit_side_len,
            preprocess_config=preprocess_cfg,
        )
    )
    active_predictor = predictor or LayoutLMv3Predictor.from_checkpoint(checkpoint_dir)

    t0 = time.perf_counter()
    loaded = load_document(candidate.image_path, document_id=candidate.document_id)
    ocr_doc = active_ocr.extract_document(loaded)
    ocr_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    extraction = extract_from_ocr_and_model(
        [page.image for page in loaded.pages],
        ocr_doc,
        active_predictor,
    )
    model_elapsed = time.perf_counter() - t1

    t2 = time.perf_counter()
    validation = validate_extraction_result(extraction)
    validation_elapsed = time.perf_counter() - t2

    ocr_json_path = save_ocr_result(ocr_doc, run_dir / "ocr.json")
    extraction_json_path = save_extraction_result(extraction, run_dir / "extraction.json")
    validation_json_path = run_dir / "validation.json"
    validation_json_path.write_text(validation.model_dump_json(indent=2), encoding="utf-8")

    annotated_paths: list[Path] = []
    for page in loaded.pages:
        if len(loaded.pages) == 1:
            img_out = run_dir / "annotated.png"
        else:
            img_out = run_dir / f"annotated_page_{page.page_number}.png"
        annotated_paths.append(
            render_annotated_image(
                page.image,
                extraction,
                img_out,
                page_number=page.page_number,
            )
        )

    if track_history:
        _record_used_image(history_path, candidate, run_dir)
        used_count = used_before + 1
    else:
        used_count = 0

    word_count = sum(len(page.words) for page in ocr_doc.pages)
    return DemoRunArtifacts(
        candidate=candidate,
        run_dir=run_dir,
        ocr_json_path=ocr_json_path,
        extraction_json_path=extraction_json_path,
        validation_json_path=validation_json_path,
        annotated_image_paths=annotated_paths,
        ocr_elapsed_sec=ocr_elapsed,
        model_elapsed_sec=model_elapsed,
        validation_elapsed_sec=validation_elapsed,
        ocr_word_count=word_count,
        extraction=extraction,
        validation=validation,
        used_count=used_count,
        pool_size=pool_size,
    )


def format_demo_summary(artifacts: DemoRunArtifacts) -> str:
    """Format a readable terminal summary suitable for a live faculty demo."""
    c = artifacts.candidate
    val = artifacts.validation
    ext = val.extraction

    lines = [
        "=" * 74,
        "ACT – LIVE DOCUMENT INTELLIGENCE DEMO",
        "=" * 74,
        f"Document ID   : {c.document_id}",
        f"Source        : {c.source}",
        f"Input Image   : {c.image_path}",
    ]
    if c.source != "explicit":
        lines.append(
            f"Unseen Pool   : {artifacts.used_count} / {artifacts.pool_size} used "
            f"({artifacts.pool_size - artifacts.used_count} remaining)"
        )
    lines.extend(
        [
            f"OCR Tokens    : {artifacts.ocr_word_count} words ({artifacts.ocr_elapsed_sec:.2f}s)",
            f"LayoutLMv3    : {artifacts.model_elapsed_sec:.2f}s | Validation: {artifacts.validation_elapsed_sec:.3f}s",
            f"Overall Status: {val.overall_status.value} | requires_review={val.requires_review}",
            "-" * 74,
            "EXTRACTED & VALIDATED COMMON FIELDS",
        ]
    )

    common = ext.common_fields.model_dump(mode="json", exclude_none=True)
    if common:
        for name, field in common.items():
            raw = field.get("raw_value")
            norm = field.get("normalized_value")
            conf = field.get("confidence")
            status = field.get("validation_status")
            conf_str = f"{conf:.3f}" if isinstance(conf, (int, float)) else "n/a"
            norm_str = f" -> normalized={norm!r}" if norm is not None else ""
            lines.append(f"  {name:22s}: {raw!r}{norm_str}  (conf={conf_str}, {status})")
    else:
        lines.append("  (none extracted)")

    if ext.line_items:
        lines.append("-" * 74)
        lines.append(f"LINE ITEMS ({len(ext.line_items)})")
        for idx, item in enumerate(ext.line_items):
            parts = []
            for key, field in item.model_dump(exclude_none=True).items():
                parts.append(f"{key}={field.get('raw_value')!r}")
            lines.append(f"  [{idx}] " + ", ".join(parts))

    if ext.activity_records:
        lines.append("-" * 74)
        lines.append(f"ACTIVITY RECORDS ({len(ext.activity_records)})")
        for idx, rec in enumerate(ext.activity_records):
            parts = [
                f"{k}={v.get('raw_value')!r}"
                for k, v in rec.model_dump(exclude_none=True).get("fields", {}).items()
            ]
            lines.append(f"  [{idx}] " + ", ".join(parts))

    if c.ground_truth:
        lines.append("-" * 74)
        lines.append("GROUND TRUTH REFERENCE (dataset answer key)")
        for k, v in c.ground_truth.items():
            lines.append(f"  {k:22s}: {v!r}")

    if val.issues:
        lines.append("-" * 74)
        lines.append(f"VALIDATION ISSUES ({len(val.issues)})")
        for issue in val.issues:
            lines.append(f"  [{issue.severity.upper()}] {issue.field_path}: {issue.message}")

    lines.extend(
        [
            "-" * 74,
            "SAVED OUTPUT FILES",
            f"  Annotated Image : {', '.join(str(p) for p in artifacts.annotated_image_paths)}",
            f"  OCR JSON        : {artifacts.ocr_json_path}",
            f"  Extraction JSON : {artifacts.extraction_json_path}",
            f"  Validation JSON : {artifacts.validation_json_path}",
            "=" * 74,
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run ACT end-to-end demo on a fresh, previously unseen test image. "
            "Auto-selected images are tracked in used_images.json so they never repeat."
        )
    )
    parser.add_argument(
        "--source",
        choices=("both", "sroie", "cord", "fuel_bill"),
        default="both",
        help="Image pool to pick an unused image from (default: both).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Explicit image/PDF path to run (does not modify used_images.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Path to fine-tuned LayoutLMv3 checkpoint directory.",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=DEFAULT_DATASETS_ROOT,
    )
    parser.add_argument(
        "--test-samples",
        type=Path,
        default=DEFAULT_TEST_SAMPLES_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--det-limit-side-len",
        type=int,
        default=960,
        help="PaddleOCR det_limit_side_len (default: 960).",
    )
    parser.add_argument(
        "--enhance-contrast",
        action="store_true",
        help="Enable CLAHE contrast enhancement before OCR.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for selecting the next unused image.",
    )
    parser.add_argument(
        "--reset-history",
        action="store_true",
        help="Clear used_images.json before selecting a new image.",
    )
    parser.add_argument(
        "--reset-only",
        action="store_true",
        help="Clear used_images.json and exit without running inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.reset_history or args.reset_only:
        history_path = reset_used_history(args.output_dir)
        print(f"Cleared demo image history: {history_path}")
        if args.reset_only:
            return

    artifacts = run_demo(
        source=args.source,
        image_path=args.image,
        checkpoint_dir=args.checkpoint,
        datasets_root=args.datasets_root,
        test_samples_path=args.test_samples,
        output_dir=args.output_dir,
        det_limit_side_len=args.det_limit_side_len,
        enhance_contrast=args.enhance_contrast,
        seed=args.seed,
    )
    print(format_demo_summary(artifacts))


if __name__ == "__main__":
    main()
