"""Lazy loader for Qwen/Qwen2.5-Omni-7B."""

from __future__ import annotations

from threading import Lock
from typing import Any

try:
    from qwen_omni_utils import process_mm_info
except Exception as exc:
    process_mm_info = None
    _QWEN_OMNI_UTILS_IMPORT_ERROR = str(exc)
else:
    _QWEN_OMNI_UTILS_IMPORT_ERROR = None


MODEL_NAME = "Qwen/Qwen2.5-Omni-7B"

_load_lock = Lock()
_model: Any | None = None
_processor: Any | None = None
_model_error: str | None = None


class ModelLoadError(RuntimeError):
    """Raised when the Qwen2.5-Omni model cannot be loaded."""


def is_model_loaded() -> bool:
    """Return whether the model and processor are already loaded in memory."""
    return _model is not None and _processor is not None


def get_model_status() -> dict[str, Any]:
    """Return lightweight model status for health checks."""
    return {
        "model_loaded": is_model_loaded(),
        "processor_loaded": _processor is not None,
        "model_name": MODEL_NAME,
        "model_error": _model_error or (
            f"qwen-omni-utils import failed: {_QWEN_OMNI_UTILS_IMPORT_ERROR}"
            if _QWEN_OMNI_UTILS_IMPORT_ERROR
            else None
        ),
    }


def get_model_and_processor() -> tuple[Any, Any]:
    """Load Qwen2.5-Omni once and return the cached model and processor."""
    global _model, _model_error, _processor

    if is_model_loaded():
        return _model, _processor

    with _load_lock:
        if is_model_loaded():
            return _model, _processor

        print(f"starting Qwen load: {MODEL_NAME}")

        if process_mm_info is None:
            _model_error = (
                "qwen-omni-utils is not installed or could not be imported. "
                f"Original error: {_QWEN_OMNI_UTILS_IMPORT_ERROR}"
            )
            print(f"Qwen load failed with error: {_model_error}")
            raise ModelLoadError(_model_error)

        try:
            from transformers import (
                Qwen2_5OmniForConditionalGeneration,
                Qwen2_5OmniProcessor,
            )
        except Exception as exc:
            _model_error = (
                "Could not import Qwen2_5OmniForConditionalGeneration or "
                "Qwen2_5OmniProcessor from transformers. Install "
                "transformers==4.52.3. If you see KeyError: qwen2_5_omni, "
                "the transformers version is wrong."
            )
            print(f"Qwen load failed with error: {_model_error}")
            raise ModelLoadError(_model_error) from exc

        try:
            _model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                torch_dtype="auto",
                device_map="auto",
            )
            _processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_NAME)
            _model_error = None
            print("Qwen loaded successfully")
        except Exception as exc:
            _model = None
            _processor = None
            _model_error = (
                f"Failed to load {MODEL_NAME}: {exc}. Check installed "
                "dependencies, available memory/GPU, Hugging Face cache or "
                "network access, and transformers==4.52.3."
            )
            print(f"Qwen load failed with error: {_model_error}")
            raise ModelLoadError(_model_error) from exc

        return _model, _processor
