"""Lightweight local CLI for calling the Carbon Bridge Colab inference API.

Uses only stdlib + Pydantic + document loading locally (zero ``torch`` or
``paddleocr`` imports).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from act.document_processing import load_document
from act.inference_client.client import RemoteInferenceClient, RemoteInferenceConfig
from act.information_extraction import save_extraction_result


def _resolve_api_key(env_var_name: str | None) -> str | None:
    if not env_var_name:
        return None
    value = os.environ.get(env_var_name)
    return value.strip() if value and value.strip() else None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Call the Carbon Bridge remote GPU inference API without local ML weights."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    health_cmd = subparsers.add_parser("health", help="Check remote API readiness.")
    health_cmd.add_argument("--base-url", required=True, help="Colab/hosted API base URL.")
    health_cmd.add_argument(
        "--api-key-env",
        default="ACT_INFERENCE_API_KEY",
        help="Environment variable holding the X-API-Key token (default: ACT_INFERENCE_API_KEY).",
    )
    health_cmd.add_argument("--timeout", type=float, default=30.0)

    extract_cmd = subparsers.add_parser(
        "extract", help="Send a PDF/image to the remote API and emit ExtractionResult JSON."
    )
    extract_cmd.add_argument("--base-url", required=True, help="Colab/hosted API base URL.")
    extract_cmd.add_argument("--file", type=Path, required=True, help="Input PDF, PNG, or JPG.")
    extract_cmd.add_argument(
        "--mode",
        choices=("hybrid", "remote"),
        default="hybrid",
        help="'hybrid' runs OCR+model remotely and BIO reconstruction locally; 'remote' calls /extract.",
    )
    extract_cmd.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    extract_cmd.add_argument(
        "--api-key-env",
        default="ACT_INFERENCE_API_KEY",
        help="Environment variable holding the X-API-Key token (default: ACT_INFERENCE_API_KEY).",
    )
    extract_cmd.add_argument("--timeout", type=float, default=120.0)
    extract_cmd.add_argument("--pdf-dpi", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None, *, client: RemoteInferenceClient | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    active_client = (
        client
        if client is not None
        else RemoteInferenceClient(
            RemoteInferenceConfig(
                base_url=args.base_url,
                api_key=_resolve_api_key(args.api_key_env),
                timeout_seconds=args.timeout,
            )
        )
    )

    if args.command == "health":
        health = active_client.health()
        print(health.model_dump_json(indent=2))
        return 0

    loaded_doc = load_document(args.file, pdf_dpi=args.pdf_dpi)
    if args.mode == "hybrid":
        result = active_client.run_ocr_and_extract_locally(loaded_doc)
    else:
        result = active_client.extract(loaded_doc)

    if args.output is not None:
        saved = save_extraction_result(result, args.output)
        print(f"Saved ExtractionResult JSON to: {saved}")
    else:
        print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
