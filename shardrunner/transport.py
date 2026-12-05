"""In-memory message transport modelling a real network.

A single network thread moves messages from per-endpoint send queues to
receiver queues after a simulated latency. It enforces:

  * **latency** - a message stays "in flight" for ``latency_s`` seconds;
  * **in-flight bytes** - every message's payload occupies sender and receiver
    buffer memory (charged through the ranks' :class:`MemoryLedger`) while it
    travels; the high-water mark of bytes in flight is recorded;
  * **drop rules** - deterministic predicates can drop a message once (used to
    inject a loss mid-handoff and prove retry/recovery);
  * **crashes** - ``crash(rank)`` kills an endpoint and purges everything still
    queued for or from it, exactly like a process disappearing;
  * **epochs** - receivers reject stale-epoch messages and count them instead
    of applying them.

Payloads containing numpy arrays are *copied* at enqueue, so independent
subprocess RSS measurements see real buffer allocations rather than shared
views.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .memory import MemoryLedger
from .state import ShardPayload

# Message kinds -------------------------------------------------------------- #
STEP_BEGIN = "step_begin"          # coord -> ranks: start one optimizer step
GRADS = "grads"                    # rank -> coord: per-param gradient slices
GRAD_AVG = "grad_avg"              # coord -> ranks: averaged gradients
WEIGHTS_SLICE = "weights_slice"    # rank -> coord: updated weight rows
WEIGHTS_INSTALL = "weights_install"  # coord -> ranks: merged new weights
STEP_DONE = "step_done"            # rank -> coord
HANDOFF_BEGIN = "handoff_begin"    # coord -> ranks (old + new)
SHARD = "shard"                    # owner -> new owner: optimizer state
SHARD_ACK = "shard_ack"            # new owner -> coord/old owner
SHARD_REQ = "shard_req"            # coord -> old owner: retransmit request
MEMBERSHIP = "membership"          # coord -> ranks: new manifest + rank set
CURSOR_UPDATE = "cursor_update"    # coord -> coord bookkeeping marker
STALE_TEST = "stale_test"          # test-only: a message from a dead epoch

CONTROL_BYTES = 256  # bookkeeping size of a header-only control message


@dataclass
class Message:
    src: int
    dst: int
    kind: str
    epoch: int
    payload: Any = None
    msg_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def nbytes(self) -> int:
        return payload_nbytes(self.payload)


def payload_nbytes(payload: Any) -> int:
    """Logical wire size of a payload."""
    if payload is None:
        return CONTROL_BYTES
    if isinstance(payload, ShardPayload):
        return payload.nbytes() + CONTROL_BYTES
    if isinstance(payload, np.ndarray):
        return int(payload.nbytes) + CONTROL_BYTES
    if isinstance(payload, dict):
        total = CONTROL_BYTES
        for v in payload.values():
            total += payload_nbytes(v)
        return total
    if isinstance(payload, (list, tuple)):
        return CONTROL_BYTES + sum(payload_nbytes(v) for v in payload)
    return CONTROL_BYTES


def _deep_copy_payload(payload: Any) -> Any:
    """Copy arrays so transport buffers are distinct allocations."""
    if isinstance(payload, ShardPayload):
        return ShardPayload.of(payload.param, payload.shape,
                               payload.momentum.copy(), payload.step,
                               payload.owner, payload.epoch)
    if isinstance(payload, np.ndarray):
        return payload.copy()
    if isinstance(payload, dict):
        return {k: _deep_copy_payload(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return type(payload)(_deep_copy_payload(v) for v in payload)
    return payload


DropRule = Callable[[Message], bool]


@dataclass
class _InFlight:
    msg: Message
    ready_at: float


class Transport:
    def __init__(self, latency_s: float = 0.005,
                 shard_extra_latency_s: float = 0.0):
        self.latency_s = latency_s
        # Extra delay applied only to SHARD messages, modelling a large state
        # transfer that is still streaming when the next batch starts. This is
        # what makes handoff/batch overlap observable rather than instantaneous.
        self.shard_extra_latency_s = shard_extra_latency_s
        self._queues: Dict[int, "queue.Queue[Message]"] = {}
        self._ledgers: Dict[int, MemoryLedger] = {}
        self._alive: Dict[int, bool] = {}
        self._sendq: "queue.Queue[Message]" = queue.Queue()
        self._inflight: List[_InFlight] = []
        self._cond = threading.Condition()
        self._drop_rules: List[DropRule] = []
        self._stopped = False
        self._stats = {
            "sent": 0, "delivered": 0, "dropped": 0, "dead_dst": 0,
            "stale_rejected": 0, "purged_on_crash": 0,
            "sent_bytes": 0, "delivered_bytes": 0, "dropped_bytes": 0,
            "inflight_peak_bytes": 0,
        }
        self._inflight_bytes = 0
        self._thread = threading.Thread(target=self._network_loop,
                                        name="transport", daemon=True)
        self._thread.start()

    # -- endpoints ---------------------------------------------------------- #
    def register(self, rank: int, q: "queue.Queue[Message]",
                 ledger: MemoryLedger) -> None:
        with self._cond:
            self._queues[rank] = q
            self._ledgers[rank] = ledger
            self._alive[rank] = True
            self._cond.notify_all()

    def is_alive(self, rank: int) -> bool:
        with self._cond:
            return self._alive.get(rank, False)

    def alive_ranks(self) -> List[int]:
        with self._cond:
            return sorted(r for r, ok in self._alive.items() if ok)

    def add_drop_rule(self, rule: DropRule) -> None:
        with self._cond:
            self._drop_rules.append(rule)

    # -- send --------------------------------------------------------------- #
    def send(self, msg: Message) -> None:
        """Enqueue a message. Raises if the sender itself is dead."""
        with self._cond:
            if not self._alive.get(msg.src, False):
                raise RuntimeError(f"dead endpoint {msg.src} cannot send")
            msg.payload = _deep_copy_payload(msg.payload)
            n = msg.nbytes()
            self._stats["sent"] += 1
            self._stats["sent_bytes"] += n
            # Sender-side send buffer allocation.
            if msg.src in self._ledgers:
                self._ledgers[msg.src].alloc(f"txbuf:{msg.msg_id}", n,
                                             f"tx-buffer:{msg.kind}")
            self._sendq.put(msg)
            self._cond.notify_all()

    def recv(self, rank: int, timeout: Optional[float] = None) -> Message:
        return self._queues[rank].get(timeout=timeout)

    # -- network thread ----------------------------------------------------- #
    def _network_loop(self) -> None:
        while True:
            with self._cond:
                if self._stopped and self._sendq.empty() and not self._inflight:
                    return
                # Drain newly sent messages into the in-flight table.
                while not self._sendq.empty():
                    msg = self._sendq.get_nowait()
                    n = msg.nbytes()
                    extra = (self.shard_extra_latency_s
                             if msg.kind == SHARD else 0.0)
                    self._inflight.append(
                        _InFlight(msg, time.monotonic() + self.latency_s + extra))
                    self._inflight_bytes += n
                    self._stats["inflight_peak_bytes"] = max(
                        self._stats["inflight_peak_bytes"], self._inflight_bytes)
                now = time.monotonic()
                due = [f for f in self._inflight if f.ready_at <= now]
                if due:
                    for f in due:
                        self._deliver_locked(f)
                    continue
                # Nothing due yet: sleep until the next deadline or a send/crash.
                wait = min((f.ready_at - now for f in self._inflight),
                           default=0.05)
                self._cond.wait(timeout=max(0.0, min(wait, 0.05)))

    def _deliver_locked(self, f: _InFlight) -> None:
        """Deliver one due message. Caller holds ``self._cond``.

        The liveness check and queue insertion are atomic with respect to
        :meth:`crash`, so a message can never land in a dead endpoint's queue.
        """
        msg = f.msg
        n = msg.nbytes()
        self._inflight.remove(f)
        self._inflight_bytes -= n
        for rule in self._drop_rules:
            try:
                hit = rule(msg)
            except Exception:
                hit = False
            if hit:
                self._stats["dropped"] += 1
                self._stats["dropped_bytes"] += n
                self._release_tx_locked(msg)
                return
        if not self._alive.get(msg.dst, False):
            self._stats["dead_dst"] += 1
            self._stats["purged_on_crash"] += 1
            self._release_tx_locked(msg)
            return
        q = self._queues[msg.dst]
        ledger = self._ledgers.get(msg.dst)
        if ledger is not None:
            ledger.alloc(f"rxbuf:{msg.msg_id}", n, f"rx-buffer:{msg.kind}")
        q.put(msg)
        self._stats["delivered"] += 1
        self._stats["delivered_bytes"] += n
        self._release_tx_locked(msg)

    def _release_tx_locked(self, msg: Message) -> None:
        ledger = self._ledgers.get(msg.src)
        if ledger is not None:
            ledger.free(f"txbuf:{msg.msg_id}", f"tx-acked:{msg.kind}")

    def ack_buffer_release(self, rank: int, msg_id: str) -> None:
        """Rank frees its receive buffer after consuming the message."""
        ledger = self._ledgers.get(rank)
        if ledger is not None:
            ledger.free(f"rxbuf:{msg_id}", "rx-consumed")

    def note_stale_rejected(self, rank: int, msg: Message) -> None:
        with self._cond:
            self._stats["stale_rejected"] += 1
        ledger = self._ledgers.get(rank)
        if ledger is not None:
            ledger.free(f"rxbuf:{msg.msg_id}", "rx-stale-rejected")

    # -- failure injection -------------------------------------------------- #
    def crash(self, rank: int) -> None:
        """Kill an endpoint: purge its queues and everything in flight to/from it."""
        with self._cond:
            if not self._alive.get(rank, False):
                return
            self._alive[rank] = False
            q = self._queues.get(rank)
            purged = 0
            if q is not None:
                while True:
                    try:
                        m = q.get_nowait()
                    except queue.Empty:
                        break
                    purged += 1
                    self._ledgers[rank].free(f"rxbuf:{m.msg_id}", "crash-purge")
            keep: List[_InFlight] = []
            for f in self._inflight:
                if f.msg.src == rank or f.msg.dst == rank:
                    purged += 1
                    self._inflight_bytes -= f.msg.nbytes()
                    if f.msg.src == rank:
                        self._release_tx_locked(f.msg)
                else:
                    keep.append(f)
            self._inflight = keep
            # Drop anything still waiting to enter the network.
            rest: List[Message] = []
            while not self._sendq.empty():
                m = self._sendq.get_nowait()
                if m.src == rank or m.dst == rank:
                    purged += 1
                    if m.src == rank:
                        self._release_tx_locked(m)
                else:
                    rest.append(m)
            for m in rest:
                self._sendq.put(m)
            self._stats["purged_on_crash"] += purged
            self._cond.notify_all()

    # -- teardown / stats --------------------------------------------------- #
    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def stats(self) -> dict:
        with self._cond:
            s = dict(self._stats)
            s["inflight_current_bytes"] = self._inflight_bytes
            return s

    def drain(self, timeout: float = 2.0) -> None:
        """Wait until nothing remains in flight (best effort)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._cond:
                if self._sendq.empty() and not self._inflight:
                    return
            time.sleep(0.005)
