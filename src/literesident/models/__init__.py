# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Inference backends, the model registry, RAM guard, and resident core."""

from literesident.models.base import (
    BackendError,
    BackendHTTPError,
    BackendTimeoutError,
    BackendUnavailableError,
    ChatMessage,
    FinishReason,
    GenerationRequest,
    GenerationResult,
    GenerationStats,
    StreamEvent,
)
from literesident.models.context import ContextOverflowError, fit_to_context
from literesident.models.guard import ModelMemoryGuard, RamBudgetError, RamDecision
from literesident.models.registry import ModelRegistry, ModelSpec
from literesident.models.resident import ResidentHealth, ResidentModel, build_backend

__all__ = [
    "BackendError",
    "BackendHTTPError",
    "BackendTimeoutError",
    "BackendUnavailableError",
    "ChatMessage",
    "ContextOverflowError",
    "FinishReason",
    "GenerationRequest",
    "GenerationResult",
    "GenerationStats",
    "ModelMemoryGuard",
    "ModelRegistry",
    "ModelSpec",
    "RamBudgetError",
    "RamDecision",
    "ResidentHealth",
    "ResidentModel",
    "StreamEvent",
    "build_backend",
    "fit_to_context",
]
