"""Converters from SROIE2019 and CORD-1000 into frozen ACT BIO format (v1.0.0)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from act.data.samples import TrainingSample, validate_bio_sequence
from act.schemas.labels import LabelSchema, load_label_schema
from act.schemas.ocr import BoundingBox

_WORD_PATTERN = re.compile(r"\S+")
_ALNUM_PATTERN = re.compile(r"[a-z0-9]+")

# Frozen mappings into ACT server/configs/labels.json v1.0.0 (57 entities / 115 labels).
SROIE_TO_ACT_ENTITY: dict[str, str] = {
    "company": "SUPPLIER_NAME",
    "date": "INVOICE_DATE",
    "address": "SUPPLIER_ADDRESS",
    "total": "TOTAL_AMOUNT",
}

CORD_TO_ACT_ENTITY: dict[str, str] = {
    "menu.nm": "LINE_ITEM_DESCRIPTION",
    "menu.cnt": "LINE_ITEM_QUANTITY",
    "menu.unitprice": "LINE_ITEM_UNIT_PRICE",
    "menu.price": "LINE_ITEM_AMOUNT",
    "menu.itemsubtotal": "LINE_ITEM_AMOUNT",
    "sub_total.subtotal_price": "SUBTOTAL",
    "sub_total.tax_price": "TAX_AMOUNT",
    "total.total_price": "TOTAL_AMOUNT",
}

# Alignment order for SROIE document-level entities:
# Match long/distinctive header fields before shorter numbers, and search
# TOTAL_AMOUNT from bottom to top so item prices are not mistakenly tagged.
_SROIE_ALIGNMENT_ORDER: tuple[tuple[str, bool], ...] = (
    ("address", False),
    ("company", False),
    ("date", False),
    ("total", True),
)


@dataclass(frozen=True)
class _WordEntry:
    text: str
    bbox: BoundingBox
    line_group: tuple[str, int] | None = None
    is_key: bool = False

    @property
    def height(self) -> int:
        return self.bbox.y1 - self.bbox.y0

    @property
    def y_center(self) -> float:
        return (self.bbox.y0 + self.bbox.y1) / 2.0


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as img:
        return img.size


def _polygon_to_clamped_bbox(
    xs: Sequence[float],
    ys: Sequence[float],
    image_width: int,
    image_height: int,
) -> BoundingBox | None:
    if not xs or not ys:
        return None
    x0 = _clamp(round(min(xs)), 0, image_width)
    y0 = _clamp(round(min(ys)), 0, image_height)
    x1 = _clamp(round(max(xs)), x0, image_width)
    y1 = _clamp(round(max(ys)), y0, image_height)
    if x1 <= x0 or y1 <= y0:
        return None
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _split_line_to_words(
    text: str,
    bbox: BoundingBox,
) -> list[_WordEntry]:
    matches = list(_WORD_PATTERN.finditer(text))
    if not matches:
        return []
    if len(matches) == 1:
        return [_WordEntry(text=matches[0].group(0), bbox=bbox)]

    total_len = len(text)
    width = bbox.x1 - bbox.x0
    entries: list[_WordEntry] = []
    for match in matches:
        wx0 = _clamp(round(bbox.x0 + width * (match.start() / total_len)), bbox.x0, bbox.x1)
        wx1 = _clamp(round(bbox.x0 + width * (match.end() / total_len)), wx0, bbox.x1)
        if wx1 <= wx0:
            # Ensure tiny tokens inside tightly packed lines keep valid non-zero width.
            if wx0 < bbox.x1:
                wx1 = wx0 + 1
            elif wx0 > bbox.x0:
                wx0 = wx1 - 1
            else:
                continue
        entries.append(
            _WordEntry(
                text=match.group(0),
                bbox=BoundingBox(x0=wx0, y0=bbox.y0, x1=wx1, y1=bbox.y1),
            )
        )
    return entries


def _sort_reading_order(entries: list[_WordEntry]) -> list[_WordEntry]:
    """Group word entries into visual lines and sort top-to-bottom, left-to-right."""
    if not entries:
        return []

    ordered = sorted(entries, key=lambda e: (e.y_center, e.bbox.x0))
    lines: list[list[_WordEntry]] = []
    stats: list[tuple[float, float, float, float]] = []

    for entry in ordered:
        best_idx: int | None = None
        best_dist = float("inf")
        for idx, (mean_y0, mean_y1, mean_cy, mean_h) in enumerate(stats):
            overlap = min(entry.bbox.y1, mean_y1) - max(entry.bbox.y0, mean_y0)
            min_h = min(float(entry.height), mean_h)
            if min_h <= 0:
                continue
            center_dist = abs(entry.y_center - mean_cy)
            if (overlap / min_h >= 0.4 or center_dist <= 0.5 * min_h) and center_dist < best_dist:
                best_idx = idx
                best_dist = center_dist

        if best_idx is None:
            lines.append([entry])
            stats.append(
                (float(entry.bbox.y0), float(entry.bbox.y1), entry.y_center, float(entry.height))
            )
        else:
            line = lines[best_idx]
            line.append(entry)
            count = len(line)
            stats[best_idx] = (
                sum(item.bbox.y0 for item in line) / count,
                sum(item.bbox.y1 for item in line) / count,
                sum(item.y_center for item in line) / count,
                sum(item.height for item in line) / count,
            )

    result: list[_WordEntry] = []
    lines.sort(
        key=lambda line: (
            sum(item.y_center for item in line) / len(line),
            min(item.bbox.x0 for item in line),
        )
    )
    for line in lines:
        line.sort(key=lambda item: (item.bbox.x0, item.bbox.y0))
        result.extend(line)
    return result


def _normalize_alnum(text: str) -> str:
    return "".join(_ALNUM_PATTERN.findall(text.casefold()))


def _find_contiguous_span(
    words: Sequence[str],
    labels: Sequence[str],
    target_text: str,
    *,
    reverse: bool = False,
) -> tuple[int, int] | None:
    """Find a contiguous unlabeled word span whose normalized text matches target_text."""
    target_norm = _normalize_alnum(target_text)
    if not target_norm:
        return None

    word_norms = [_normalize_alnum(w) for w in words]
    n = len(words)
    indices = range(n - 1, -1, -1) if reverse else range(n)

    # When searching bottom-up for numeric totals (e.g. TOTAL_AMOUNT), check both
    # exact normalized span matches and alpha-prefixed currency tokens (e.g. "RM9.00")
    # in the same bottom-up pass so an earlier item price does not steal the match.
    if reverse and any(ch.isdigit() for ch in target_norm):
        for start in range(n - 1, -1, -1):
            if labels[start] != "O" or not word_norms[start]:
                continue
            acc = ""
            for end in range(start, n):
                if labels[end] != "O":
                    break
                acc += word_norms[end]
                if acc == target_norm:
                    return start, end + 1
                if not target_norm.startswith(acc):
                    break
            token_norm = word_norms[start]
            if len(token_norm) > len(target_norm) and token_norm.endswith(target_norm):
                prefix = token_norm[: len(token_norm) - len(target_norm)]
                if prefix.isalpha():
                    return start, start + 1
    else:
        # Exact normalized concatenation match across contiguous unlabeled tokens.
        for start in indices:
            if labels[start] != "O" or not word_norms[start]:
                continue
            acc = ""
            for end in range(start, n):
                if labels[end] != "O":
                    break
                acc += word_norms[end]
                if acc == target_norm:
                    return start, end + 1
                if not target_norm.startswith(acc):
                    break

    # Third pass: target_text contains a prefix/suffix date+time mismatch (e.g., OCR keeps "25/12/2018"
    # together with punctuation). Already handled by alnum concat; handle single-token fallback for
    # addresses/company where whitespace OCR split differs slightly.
    target_tokens = [_normalize_alnum(tok) for tok in target_text.split()]
    target_tokens = [tok for tok in target_tokens if tok]
    if len(target_tokens) >= 2:
        joined = "".join(target_tokens)
        # Allow minor OCR 1-char splits by matching exact start and end word indices.
        for start in indices:
            if labels[start] != "O" or word_norms[start] != target_tokens[0]:
                continue
            acc = ""
            for end in range(start, n):
                if labels[end] != "O":
                    break
                acc += word_norms[end]
                if acc == joined:
                    return start, end + 1
                if len(acc) > len(joined):
                    break

    return None


def _parse_sroie_box_file(
    box_path: Path,
    image_width: int,
    image_height: int,
) -> list[_WordEntry]:
    raw_entries: list[_WordEntry] = []
    content = box_path.read_text(encoding="utf-8", errors="replace")
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(",", 8)
        if len(parts) < 9:
            continue
        try:
            coords = [float(p.strip()) for p in parts[:8]]
        except ValueError:
            continue
        text = parts[8].strip()
        if not text:
            continue
        xs = coords[0::2]
        ys = coords[1::2]
        bbox = _polygon_to_clamped_bbox(xs, ys, image_width, image_height)
        if bbox is None:
            continue
        raw_entries.extend(_split_line_to_words(text, bbox))
    return _sort_reading_order(raw_entries)


def find_sroie_root(base_dir: Path | str) -> Path:
    """Locate the SROIE2019 root folder containing ``train/`` and ``test/``."""
    base = Path(base_dir)
    for candidate in (base, base / "SROIE2019"):
        if (candidate / "train" / "img").is_dir() and (candidate / "train" / "box").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find SROIE2019 layout (train/img, train/box) under '{base}'."
    )


def find_cord_root(base_dir: Path | str) -> Path:
    """Locate the CORD root folder containing ``train/``, ``dev/``, and ``test/``."""
    base = Path(base_dir)
    for candidate in (base, base / "CORD", base / "CORD" / "CORD"):
        if (candidate / "train" / "json").is_dir() and (candidate / "train" / "image").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find CORD layout (train/image, train/json) under '{base}'."
    )


def _find_matching_image(img_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = img_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def convert_sroie_document(
    image_path: Path,
    box_path: Path,
    entities_path: Path,
    *,
    split: str,
    label_schema: LabelSchema | None = None,
    compute_hash: bool = True,
    root_for_relpath: Path | None = None,
) -> TrainingSample:
    """Convert one SROIE2019 document into a validated ACT ``TrainingSample``."""
    schema = label_schema if label_schema is not None else load_label_schema()
    image_width, image_height = _read_image_size(image_path)
    entries = _parse_sroie_box_file(box_path, image_width, image_height)
    raw_entities = json.loads(entities_path.read_text(encoding="utf-8", errors="replace"))

    words = [entry.text for entry in entries]
    pixel_boxes = [entry.bbox.to_list() for entry in entries]
    norm_boxes = [
        entry.bbox.normalize_to_1000(image_width, image_height) for entry in entries
    ]
    labels = ["O"] * len(words)
    unmatched_entities: dict[str, str] = {}

    for sroie_key, search_reverse in _SROIE_ALIGNMENT_ORDER:
        target_value = raw_entities.get(sroie_key)
        if not isinstance(target_value, str) or not target_value.strip():
            continue
        act_entity = SROIE_TO_ACT_ENTITY[sroie_key]
        span = _find_contiguous_span(words, labels, target_value, reverse=search_reverse)
        if span is None:
            unmatched_entities[sroie_key] = target_value
            continue
        start, end = span
        labels[start] = f"B-{act_entity}"
        for idx in range(start + 1, end):
            labels[idx] = f"I-{act_entity}"

    validate_bio_sequence(labels, label_schema=schema)

    stored_path = (
        str(image_path.relative_to(root_for_relpath))
        if root_for_relpath is not None
        else str(image_path)
    )
    return TrainingSample(
        document_id=f"sroie2019:{split}:{image_path.stem}",
        source_dataset="sroie2019",
        source_split=split,
        image_path=stored_path.replace("\\", "/"),
        image_width=image_width,
        image_height=image_height,
        image_sha256=_sha256_file(image_path) if compute_hash else None,
        words=words,
        boxes=norm_boxes,
        pixel_boxes=pixel_boxes,
        labels=labels,
        metadata={
            "annotation_source": "document_entity_alignment",
            "unmatched_entities": unmatched_entities,
            "raw_entities": raw_entities,
        },
    )


def convert_sroie_dataset(
    base_dir: Path | str,
    *,
    splits: Sequence[str] = ("train", "test"),
    label_schema: LabelSchema | None = None,
    limit_per_split: int | None = None,
    compute_hash: bool = True,
    root_for_relpath: Path | None = None,
) -> dict[str, list[TrainingSample]]:
    """Convert SROIE2019 splits into ACT ``TrainingSample`` lists."""
    schema = label_schema if label_schema is not None else load_label_schema()
    root = find_sroie_root(base_dir)
    results: dict[str, list[TrainingSample]] = {}

    for split in splits:
        split_dir = root / split
        img_dir = split_dir / "img"
        box_dir = split_dir / "box"
        entities_dir = split_dir / "entities"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing SROIE2019 split directory: {split_dir}")

        box_files = sorted(box_dir.glob("*.txt"))
        if limit_per_split is not None:
            box_files = box_files[:limit_per_split]

        samples: list[TrainingSample] = []
        for box_path in box_files:
            stem = box_path.stem
            image_path = _find_matching_image(img_dir, stem)
            entities_path = entities_dir / f"{stem}.txt"
            if image_path is None or not entities_path.is_file():
                continue
            samples.append(
                convert_sroie_document(
                    image_path,
                    box_path,
                    entities_path,
                    split=split,
                    label_schema=schema,
                    compute_hash=compute_hash,
                    root_for_relpath=root_for_relpath,
                )
            )
        results[split] = samples

    return results


def convert_cord_document(
    image_path: Path,
    json_path: Path,
    *,
    split: str,
    label_schema: LabelSchema | None = None,
    compute_hash: bool = True,
    root_for_relpath: Path | None = None,
) -> TrainingSample:
    """Convert one CORD-1000 document into a validated ACT ``TrainingSample``.

    CORD ``is_key == 1`` tokens (field captions such as ``Total`` or ``Sub-Total``)
    are tagged ``O`` so only field value tokens receive BIO entity labels.
    """
    schema = label_schema if label_schema is not None else load_label_schema()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_size = payload.get("meta", {}).get("image_size") or {}
    width = image_size.get("width")
    height = image_size.get("height")
    if not width or not height:
        width, height = _read_image_size(image_path)
    image_width, image_height = int(width), int(height)

    raw_entries: list[_WordEntry] = []
    unmapped_categories: set[str] = set()
    for line_idx, valid_line in enumerate(payload.get("valid_line", [])):
        category = valid_line.get("category") or ""
        group_id = valid_line.get("group_id")
        if not isinstance(group_id, int):
            group_id = line_idx
        act_entity = CORD_TO_ACT_ENTITY.get(category)
        if act_entity is None and category:
            unmapped_categories.add(category)

        for word_obj in valid_line.get("words", []):
            raw_text = word_obj.get("text")
            if not isinstance(raw_text, str):
                continue
            text = raw_text.strip()
            if not text:
                continue
            quad = word_obj.get("quad")
            if not isinstance(quad, dict):
                continue
            try:
                xs = [float(quad["x1"]), float(quad["x2"]), float(quad["x3"]), float(quad["x4"])]
                ys = [float(quad["y1"]), float(quad["y2"]), float(quad["y3"]), float(quad["y4"])]
            except (KeyError, TypeError, ValueError):
                continue
            bbox = _polygon_to_clamped_bbox(xs, ys, image_width, image_height)
            if bbox is None:
                continue

            is_key = bool(word_obj.get("is_key", 0))
            line_group = (act_entity, group_id) if (act_entity and not is_key) else None
            raw_entries.append(
                _WordEntry(
                    text=text,
                    bbox=bbox,
                    line_group=line_group,
                    is_key=is_key,
                )
            )

    sorted_entries = _sort_reading_order(raw_entries)
    words: list[str] = []
    pixel_boxes: list[list[int]] = []
    norm_boxes: list[list[int]] = []
    labels: list[str] = []

    prev_group: tuple[str, int] | None = None
    for entry in sorted_entries:
        words.append(entry.text)
        pixel_boxes.append(entry.bbox.to_list())
        norm_boxes.append(entry.bbox.normalize_to_1000(image_width, image_height))
        if entry.line_group is None:
            labels.append("O")
            prev_group = None
        else:
            entity, _ = entry.line_group
            prefix = "I" if entry.line_group == prev_group else "B"
            labels.append(f"{prefix}-{entity}")
            prev_group = entry.line_group

    validate_bio_sequence(labels, label_schema=schema)

    stored_path = (
        str(image_path.relative_to(root_for_relpath))
        if root_for_relpath is not None
        else str(image_path)
    )
    return TrainingSample(
        document_id=f"cord-1000:{split}:{json_path.stem}",
        source_dataset="cord-1000",
        source_split=split,
        image_path=stored_path.replace("\\", "/"),
        image_width=image_width,
        image_height=image_height,
        image_sha256=_sha256_file(image_path) if compute_hash else None,
        words=words,
        boxes=norm_boxes,
        pixel_boxes=pixel_boxes,
        labels=labels,
        metadata={
            "annotation_source": "cord_word_quad",
            "unmapped_categories": sorted(unmapped_categories),
        },
    )


def convert_cord_dataset(
    base_dir: Path | str,
    *,
    splits: Sequence[str] = ("train", "dev", "test"),
    label_schema: LabelSchema | None = None,
    limit_per_split: int | None = None,
    compute_hash: bool = True,
    root_for_relpath: Path | None = None,
) -> dict[str, list[TrainingSample]]:
    """Convert CORD-1000 splits into ACT ``TrainingSample`` lists."""
    schema = label_schema if label_schema is not None else load_label_schema()
    root = find_cord_root(base_dir)
    results: dict[str, list[TrainingSample]] = {}

    for split in splits:
        split_dir = root / split
        img_dir = split_dir / "image"
        json_dir = split_dir / "json"
        if not json_dir.is_dir():
            raise FileNotFoundError(f"Missing CORD split directory: {split_dir}")

        json_files = sorted(json_dir.glob("*.json"))
        if limit_per_split is not None:
            json_files = json_files[:limit_per_split]

        samples: list[TrainingSample] = []
        for json_path in json_files:
            image_path = _find_matching_image(img_dir, json_path.stem)
            if image_path is None:
                continue
            samples.append(
                convert_cord_document(
                    image_path,
                    json_path,
                    split=split,
                    label_schema=schema,
                    compute_hash=compute_hash,
                    root_for_relpath=root_for_relpath,
                )
            )
        results[split] = samples

    return results


def compute_dataset_stats(samples: Sequence[TrainingSample]) -> dict[str, Any]:
    """Compute summary statistics and entity counts for converted samples."""
    entity_span_counts: Counter[str] = Counter()
    entity_token_counts: Counter[str] = Counter()
    unmatched_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    total_tokens = 0
    labeled_tokens = 0

    for sample in samples:
        dataset_counts[sample.source_dataset] += 1
        for label in sample.labels:
            total_tokens += 1
            if label == "O":
                continue
            labeled_tokens += 1
            entity = LabelSchema.strip_bio_prefix(label)
            entity_token_counts[entity] += 1
            if label.startswith("B-"):
                entity_span_counts[entity] += 1
        for key in sample.metadata.get("unmatched_entities", {}):
            unmatched_counts[key] += 1

    return {
        "num_documents": len(samples),
        "by_dataset": dict(sorted(dataset_counts.items())),
        "total_tokens": total_tokens,
        "labeled_tokens": labeled_tokens,
        "labeled_token_ratio": round(labeled_tokens / total_tokens, 4) if total_tokens else 0.0,
        "entity_span_counts": dict(sorted(entity_span_counts.items())),
        "entity_token_counts": dict(sorted(entity_token_counts.items())),
        "unmatched_entity_counts": dict(sorted(unmatched_counts.items())),
    }
