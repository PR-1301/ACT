"""Lightweight offline unit tests for Label Studio BIO annotation bridge."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from act.data import (
    check_no_leakage,
    export_label_studio_config,
    export_ocr_documents_to_label_studio_tasks,
    export_ocr_json_dir_to_label_studio,
    import_label_studio_annotations,
    split_samples,
)
from act.ocr.paddle_ocr import save_ocr_result
from act.schemas.labels import load_label_schema
from act.schemas.ocr import BoundingBox, OCRDocumentResult, OCRPageResult, OCRWord


def _sample_ocr_doc(doc_id: str = "elec-001") -> OCRDocumentResult:
    return OCRDocumentResult(
        document_id=doc_id,
        source_filename=f"{doc_id}.png",
        pages=[
            OCRPageResult(
                page_number=1,
                image_width=1000,
                image_height=1000,
                words=[
                    OCRWord(
                        text="Usage",
                        bbox=BoundingBox(x0=50, y0=100, x1=150, y1=140),
                        confidence=0.96,
                    ),
                    OCRWord(
                        text="1,250",
                        bbox=BoundingBox(x0=200, y0=100, x1=300, y1=140),
                        confidence=0.98,
                    ),
                    OCRWord(
                        text="kWh",
                        bbox=BoundingBox(x0=320, y0=100, x1=390, y1=140),
                        confidence=0.99,
                    ),
                    OCRWord(
                        text="Solar",
                        bbox=BoundingBox(x0=50, y0=200, x1=150, y1=240),
                        confidence=0.95,
                    ),
                    OCRWord(
                        text="Grid",
                        bbox=BoundingBox(x0=160, y0=200, x1=250, y1=240),
                        confidence=0.95,
                    ),
                ],
            )
        ],
    )


class TestLabelStudioExport:
    def test_xml_config_contains_all_frozen_entities_and_parses(self) -> None:
        schema = load_label_schema()
        xml_text = export_label_studio_config(schema)
        root = ET.fromstring(xml_text)
        assert root.tag == "View"

        label_values = {
            node.attrib["value"] for node in root.findall("./Labels/Label")
        }
        assert label_values == set(schema.entity_types)
        assert len(label_values) == 57
        assert not any(v.startswith("REFRIGERANT_") for v in label_values)
        assert "STEAM_UNIT" not in label_values

    def test_export_ocr_json_dir_to_label_studio(self, tmp_path: Path) -> None:
        ocr_dir = tmp_path / "ocr_outputs"
        save_ocr_result(_sample_ocr_doc("bill_1"), ocr_dir / "bill_1.json")
        # Underscore metadata files (e.g. _batch_summary.json) must be ignored.
        (ocr_dir / "_batch_summary.json").write_text("{}", encoding="utf-8")

        tasks_path, config_path, count = export_ocr_json_dir_to_label_studio(
            ocr_dir,
            tmp_path / "ls" / "tasks.json",
            output_config_path=tmp_path / "ls" / "config.xml",
            image_prefix="/data/local-files/?d=fuel_bill/",
        )
        assert count == 1
        assert tasks_path.is_file()
        assert config_path is not None and config_path.is_file()

        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        assert tasks[0]["data"]["image"] == "/data/local-files/?d=fuel_bill/bill_1.png"
        assert tasks[0]["data"]["full_text"] == "Usage 1,250 kWh Solar Grid"
        assert tasks[0]["meta"]["word_char_spans"][1] == [6, 11]


class TestLabelStudioImport:
    def test_imports_text_spans_and_rectanglelabels_into_bio_samples(self, tmp_path: Path) -> None:
        img_path = tmp_path / "elec-001.png"
        Image.new("RGB", (1000, 1000), color="white").save(img_path)

        tasks = export_ocr_documents_to_label_studio_tasks([_sample_ocr_doc("elec-001")])
        # Add an unannotated second task to verify clean skipping.
        tasks.extend(export_ocr_documents_to_label_studio_tasks([_sample_ocr_doc("elec-002")]))

        full_text = tasks[0]["data"]["full_text"]
        # Annotate "1,250" as ELECTRICITY_CONSUMPTION, "kWh" as ELECTRICITY_UNIT,
        # and box covering "Solar Grid" (x: 4..26%, y: 19..25%) as SUPPLIER_NAME.
        start_num = full_text.index("1,250")
        start_unit = full_text.index("kWh")
        tasks[0]["annotations"] = [
            {
                "was_cancelled": False,
                "result": [
                    {
                        "type": "labels",
                        "value": {
                            "start": start_num,
                            "end": start_num + len("1,250"),
                            "labels": ["ELECTRICITY_CONSUMPTION"],
                        },
                    },
                    {
                        "type": "labels",
                        "value": {
                            "start": start_unit,
                            "end": start_unit + len("kWh"),
                            "labels": ["ELECTRICITY_UNIT"],
                        },
                    },
                    {
                        "type": "rectanglelabels",
                        "value": {
                            "x": 4.0,
                            "y": 19.0,
                            "width": 22.0,
                            "height": 6.0,
                            "rectanglelabels": ["SUPPLIER_NAME"],
                        },
                    },
                ],
            }
        ]

        report = import_label_studio_annotations(tasks, images_root=tmp_path)
        assert len(report.samples) == 1
        assert report.skipped_unannotated == ["carbon_bridge_annotated:elec-002:p1"]

        sample = report.samples[0]
        assert sample.image_sha256 is not None
        assert sample.labels == [
            "O",
            "B-ELECTRICITY_CONSUMPTION",
            "B-ELECTRICITY_UNIT",
            "B-SUPPLIER_NAME",
            "I-SUPPLIER_NAME",
        ]

        splits = split_samples(report.samples, train_ratio=1.0, val_ratio=0.0, test_ratio=0.0)
        assert check_no_leakage(splits).has_leakage is False

    def test_rejects_unknown_entity_outside_frozen_schema(self) -> None:
        tasks = export_ocr_documents_to_label_studio_tasks([_sample_ocr_doc("bad")])
        tasks[0]["annotations"] = [
            {
                "was_cancelled": False,
                "result": [
                    {
                        "type": "labels",
                        "value": {
                            "start": 0,
                            "end": 5,
                            "labels": ["REFRIGERANT_TYPE"],
                        },
                    }
                ],
            }
        ]
        with pytest.raises(ValueError, match="Unknown entity label 'REFRIGERANT_TYPE'"):
            import_label_studio_annotations(tasks, compute_hash=False)
