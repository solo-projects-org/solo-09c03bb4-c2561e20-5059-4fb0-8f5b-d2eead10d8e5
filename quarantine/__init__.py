"""Outlier quarantine API for vector ingestion.

Public entry points:

* :class:`quarantine.engine.QuarantineEngine` - the framework-independent
  state machine and numerical core;
* :func:`quarantine.server.create_server` / ``python -m quarantine.server``
  - the stdlib-only HTTP service;
* the module-level functional facade in :mod:`quarantine.engine`.
"""

from .engine import (
    ApiError,
    QuarantineEngine,
    check,
    default_engine,
    discard_order,
    order_status,
    remove_batch,
    reset,
    state,
    transfer_order,
    write_batch,
)
from .mathcore import Model, build_model, build_batch, mahalanobis_d2

__all__ = [
    "ApiError",
    "QuarantineEngine",
    "default_engine",
    "reset",
    "write_batch",
    "remove_batch",
    "check",
    "order_status",
    "discard_order",
    "transfer_order",
    "state",
    "Model",
    "build_model",
    "build_batch",
    "mahalanobis_d2",
]

__version__ = "1.0.0"
