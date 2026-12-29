"""Structural, weight-free entry point for offline PyTorch factories."""
from threading import RLock

from ..common.contracts import Failure, InputError

_capture_lock = RLock()


def _blocked(*args, **kwargs):
    raise InputError("real_execution", "capture")


def capture(factory, tensors, loss, registry):
    """Only declared logical blocks may enter a newly traced TrainingGraph.

    Historical bundles remain readable through ModelAnalyzer.load. An unknown
    module needs a block declaration and must not fall through to kernel tracing.
    """
    from .capture import capture_ir

    draft = capture_ir(factory, tensors, loss, registry)
    return draft if isinstance(draft, Failure) else draft.reference
