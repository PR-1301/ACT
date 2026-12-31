"""Hosted GPU FastAPI inference server wrapper (lazy FastAPI import)."""

from act.inference_server.app import create_inference_app

__all__ = ["create_inference_app"]
