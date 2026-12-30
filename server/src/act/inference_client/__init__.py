"""Lightweight remote AI inference client for local Carbon Bridge development."""

from act.inference_client.client import (
    HealthResponse,
    OCRRequestPayload,
    PageImagePayload,
    PredictRequestPayload,
    RemoteInferenceClient,
    RemoteInferenceConfig,
    RemoteInferenceError,
    decode_image_base64,
    encode_pil_image_base64,
)

__all__ = [
    "HealthResponse",
    "OCRRequestPayload",
    "PageImagePayload",
    "PredictRequestPayload",
    "RemoteInferenceClient",
    "RemoteInferenceConfig",
    "RemoteInferenceError",
    "decode_image_base64",
    "encode_pil_image_base64",
]
