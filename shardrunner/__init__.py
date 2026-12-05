"""Lightweight training runner with optimizer-state sharding.

Modules:
  state     - parameter specs, optimizer shards, manifests, data cursor, checkpoints
  memory    - deterministic per-rank memory accounting ledgers
  transport - in-memory message transport modelling latency, in-flight bytes, drops, crashes
  runner    - rank threads, coordinator, handoff strategies, single-process reference
  experiments - scenario definitions, measurement, reporting
  tests     - invariant and failure-injection tests
"""

from .state import (
    DTYPE,
    DataCursor,
    ParamSpec,
    ShardEntry,
    ShardManifest,
    ShardPayload,
    build_model_specs,
    init_weights,
    make_dataset,
    tensor_checksum,
)

__all__ = [
    "DTYPE",
    "DataCursor",
    "ParamSpec",
    "ShardEntry",
    "ShardManifest",
    "ShardPayload",
    "build_model_specs",
    "init_weights",
    "make_dataset",
    "tensor_checksum",
]
