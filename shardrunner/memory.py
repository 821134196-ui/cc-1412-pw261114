"""Deterministic per-rank memory accounting.

Real OS RSS mixes page-cache effects, interpreter overhead and allocator
behavior, so the experiment's primary memory numbers come from an explicit
ledger: every logical buffer a rank holds (weights, optimizer momentum,
transport receive/send buffers, transient full-state copies) is allocated and
released through a :class:`MemoryLedger`, which keeps a timestamped timeline and
records the high-water mark. A separate subprocess ``ru_maxrss`` measurement
(see ``experiments.measure_rss``) cross-checks the qualitative result.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class TimelinePoint:
    t: int          # monotonic event counter (deterministic, no wall clock)
    label: str
    delta: int      # signed byte change
    total: int      # bytes held after the change


@dataclass
class MemoryLedger:
    """Per-rank allocation ledger.

    Buffers are named allocations (one name may be held at a time; re-allocating
    a name first releases the old allocation). This models a process address
    space closely enough to compare the two handoff strategies.
    """

    rank: int
    _t: int = 0
    _total: int = 0
    _peak: int = 0
    _peak_label: str = ""
    _allocs: Dict[str, int] = field(default_factory=dict)
    _timeline: List[TimelinePoint] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def alloc(self, name: str, nbytes: int, label: str = "") -> None:
        with self._lock:
            if name in self._allocs:
                # Re-alloc: release old first, then take new (models reuse).
                self._record(-self._allocs.pop(name), f"realloc-release:{name}")
            self._allocs[name] = int(nbytes)
            self._record(int(nbytes), label or f"alloc:{name}")

    def free(self, name: str, label: str = "") -> None:
        with self._lock:
            if name not in self._allocs:
                return
            nbytes = self._allocs.pop(name)
            self._record(-nbytes, label or f"free:{name}")

    def _record(self, delta: int, label: str) -> None:
        self._t += 1
        self._total += delta
        self._timeline.append(TimelinePoint(self._t, label, delta, self._total))
        if self._total > self._peak:
            self._peak = self._total
            self._peak_label = label

    @property
    def current(self) -> int:
        return self._total

    @property
    def peak(self) -> int:
        return self._peak

    @property
    def peak_label(self) -> str:
        return self._peak_label

    def held(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._allocs)

    def timeline(self) -> List[TimelinePoint]:
        with self._lock:
            return list(self._timeline)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "rank": self.rank,
                "current_bytes": self._total,
                "peak_bytes": self._peak,
                "peak_label": self._peak_label,
                "held": dict(self._allocs),
                "n_events": len(self._timeline),
            }


def aggregate_peaks(ledgers: Dict[int, MemoryLedger]) -> dict:
    """Roll up per-rank ledgers into experiment-level memory statistics."""
    per_rank = {r: {"peak": l.peak, "peak_label": l.peak_label,
                    "end": l.current} for r, l in sorted(ledgers.items())}
    peak_rank = max(per_rank, key=lambda r: per_rank[r]["peak"])
    return {
        "per_rank": per_rank,
        "max_peak_bytes": per_rank[peak_rank]["peak"],
        "max_peak_rank": peak_rank,
        "max_peak_label": per_rank[peak_rank]["peak_label"],
        "sum_peak_bytes": sum(v["peak"] for v in per_rank.values()),
        "end_bytes_total": sum(v["end"] for v in per_rank.values()),
    }


def peak_during_window(ledger: MemoryLedger, label_contains: str) -> Tuple[int, str]:
    """Peak inside timeline events whose label contains ``label_contains``."""
    best, best_label = 0, ""
    for p in ledger.timeline():
        if label_contains in p.label and p.total > best:
            best, best_label = p.total, p.label
    return best, best_label


# Labels that only occur while optimizer state is being handed to a new rank:
# shard receive buffers, staged shard commits, and full-copy foreign receipts.
HANDOFF_LABELS = ("rx-buffer:shard", "shard-commit", "full-copy", "shard-stage")


def handoff_peak(ledger: MemoryLedger) -> Tuple[int, str]:
    """High-water mark reached while shard state is streaming into this rank.

    The overall per-rank peak is usually dominated by steady-step buffers
    (weights/gradient installs), which are identical across strategies. This
    window isolates the handoff itself, where full-copy floods every new rank
    with the entire optimizer state while point-to-point sends each rank only
    the shards it will own -- the memory distinction the experiment targets.
    """
    best, best_label = 0, ""
    for p in ledger.timeline():
        # Sample the live total only at handoff events; at those instants the
        # ledger holds whatever shard buffers are currently resident, which is
        # exactly the footprint of the streaming state transfer.
        if any(tag in p.label for tag in HANDOFF_LABELS) and p.total > best:
            best, best_label = p.total, p.label
    return best, best_label


def aggregate_handoff_peaks(ledgers: Dict[int, MemoryLedger]) -> dict:
    per_rank = {r: {"handoff_peak": handoff_peak(l)[0],
                    "handoff_peak_label": handoff_peak(l)[1]}
                for r, l in sorted(ledgers.items())}
    ranked = max(per_rank, key=lambda r: per_rank[r]["handoff_peak"])
    return {
        "per_rank": per_rank,
        "max_handoff_peak_bytes": per_rank[ranked]["handoff_peak"],
        "max_handoff_peak_rank": ranked,
        "max_handoff_peak_label": per_rank[ranked]["handoff_peak_label"],
    }


# Labels for buffers that materialize optimizer state arriving over the wire.
# shard-commit = owned state a point-to-point receiver keeps;
# full-copy-receipt-foreign = foreign state a full-copy receiver must buffer
# and then trim; rx-buffer:shard = the wire receive buffer in both strategies.
SHARD_RECEIPT_LABELS = ("shard-commit", "full-copy-receipt-foreign")


def cumulative_shard_bytes(ledger: MemoryLedger) -> int:
    """Total optimizer-state bytes this rank materialized during the handoff.

    Unlike the high-water mark, which depends on thread interleaving, this is a
    pure cumulative count of shard payloads received, so it is deterministic in
    the strategy: a full-copy rank buffers EVERY old owner's state (owned plus
    foreign), while a point-to-point rank materializes only the shards it owns.
    """
    total = 0
    for p in ledger.timeline():
        if p.delta > 0 and any(tag in p.label for tag in SHARD_RECEIPT_LABELS):
            total += p.delta
    return total


def aggregate_shard_bytes(ledgers: Dict[int, MemoryLedger]) -> dict:
    per_rank = {r: cumulative_shard_bytes(l)
                for r, l in sorted(ledgers.items())}
    return {
        "per_rank_bytes": per_rank,
        "max_rank": max(per_rank, key=lambda r: per_rank[r]) if per_rank else -1,
        "max_per_rank_bytes": max(per_rank.values()) if per_rank else 0,
        "total_bytes": sum(per_rank.values()),
    }
