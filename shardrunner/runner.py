"""Sharded training runtime: rank threads, coordinator, handoffs, reference run.

Execution model
---------------
Each "process" is a :class:`Rank` thread talking through a :class:`Transport`.
The :class:`Coordinator` drives deterministic optimizer steps; a
:class:`HandoffManager` thread owns membership changes (resharding) so that
shard transfers can overlap the next data batch while the coordinator waits on
the handoff barrier.

Ownership invariant
-------------------
For every parameter, exactly one live rank holds the authoritative
``(momentum, step)`` pair. Transfers are fenced by an epoch number: messages
from a dead epoch are rejected, and per-parameter commits are idempotent
(deduped on ``(epoch, param)``), so retries after a dropped message or a
crashed peer cannot double-apply state.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .memory import MemoryLedger
from .state import (
    DTYPE,
    DataCursor,
    ParamSpec,
    ShardEntry,
    ShardManifest,
    ShardPayload,
    load_payload_from_ckpt,
    read_rank_shards,
    shard_path,
    write_cursor,
    write_manifest,
    write_rank_shards,
)
from .transport import (
    GRAD_AVG,
    GRADS,
    HANDOFF_BEGIN,
    MEMBERSHIP,
    Message,
    SHARD,
    SHARD_ACK,
    SHARD_REQ,
    STEP_BEGIN,
    STEP_DONE,
    WEIGHTS_INSTALL,
    WEIGHTS_SLICE,
    Transport,
)

COORD = -1
HANDOFF_MGR = -2
P2P = "p2p"
FULL_COPY = "full-copy"


class RankRetired(Exception):
    """Raised inside a rank when it has been retired after a handoff."""

    def __init__(self, rank: int):
        super().__init__(f"rank {rank} retired")
        self.rank = rank


class ProgressDeadline:
    """Progress-based timeout robust to thread starvation.

    A plain wall-clock deadline fires while a thread is descheduled under CPU
    contention, turning ordinary slowness into a false failure. Instead we fail
    only after ``quiet_s`` with no observable progress (message/ack received),
    while keeping a generous absolute ``hard_s`` ceiling as a final backstop.
    """

    def __init__(self, quiet_s: float = 5.0, hard_s: float = 120.0):
        self.quiet_s = quiet_s
        self.hard_s = hard_s
        now = time.monotonic()
        self._start = now
        self._last_progress = now

    def note_progress(self) -> None:
        self._last_progress = time.monotonic()

    def expired(self) -> bool:
        now = time.monotonic()
        if now - self._start > self.hard_s:
            return True
        return (now - self._last_progress) > self.quiet_s


# --------------------------------------------------------------------------- #
# Model math (shared by sharded ranks and the single-process reference)
# --------------------------------------------------------------------------- #
def _assemble(specs: List[ParamSpec], weights: Dict[str, np.ndarray]
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    hidden = sum(1 for s in specs if s.name.startswith("w0."))
    W0 = np.stack([weights[f"w0.{r}"] for r in range(hidden)])
    b0 = weights["b0"]
    W1 = np.stack([weights[f"w1.{r}"] for r in range(hidden)])
    b1 = weights["b1"]
    return W0, b0, W1, b1, hidden


def forward_backward(specs: List[ParamSpec], weights: Dict[str, np.ndarray],
                     X: np.ndarray, y: np.ndarray
                     ) -> Tuple[Dict[str, np.ndarray], float]:
    """Per-microbatch gradients, averaged over the microbatch."""
    W0, b0, W1, b1, hidden = _assemble(specs, weights)
    z1 = X @ W0.T + b0
    a1 = np.tanh(z1)
    z2 = a1 @ W1.T + b1
    a2 = np.tanh(z2)
    mb = X.shape[0]
    logit = a2.mean(axis=1)
    p = 1.0 / (1.0 + np.exp(-logit))
    eps = 1e-12
    loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

    dlogit = (p - y) / mb
    da2 = dlogit[:, None] / hidden
    dz2 = da2 * (1 - a2**2)
    gW1 = dz2.T @ a1
    gb1 = dz2.sum(axis=0)
    da1 = dz2 @ W1
    dz1 = da1 * (1 - a1**2)
    gW0 = dz1.T @ a0 if False else dz1.T @ X
    gb0 = dz1.sum(axis=0)

    grads: Dict[str, np.ndarray] = {}
    for r in range(hidden):
        grads[f"w0.{r}"] = gW0[r].copy()
        grads[f"w1.{r}"] = gW1[r].copy()
    grads["b0"] = gb0
    grads["b1"] = gb1
    return grads, loss


def momentum_update(weights: Dict[str, np.ndarray],
                    grads: Dict[str, np.ndarray],
                    shards: Dict[str, ShardPayload],
                    lr: float, beta: float) -> Dict[str, np.ndarray]:
    """Apply SGD-with-momentum to owned parameters, in deterministic name order."""
    updates: Dict[str, np.ndarray] = {}
    for name in sorted(grads):
        if name not in shards:
            continue
        pl = shards[name]
        m = beta * pl.momentum + grads[name]
        pl.momentum = m.astype(DTYPE)
        pl.step += 1
        updates[name] = (weights[name] - lr * pl.momentum).astype(DTYPE)
    return updates


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class StepRecord:
    step: int
    epoch: int
    world: List[int]
    loss: float
    indices: List[int]
    shard_commits_before_batch: List[str] = field(default_factory=list)
    shard_commits_after_batch: List[str] = field(default_factory=list)


@dataclass
class HandoffRecord:
    epoch: int
    strategy: str
    old_ranks: List[int]
    new_ranks: List[int]
    retries: int = 0
    recovered_from_ckpt: int = 0
    crashed: List[int] = field(default_factory=list)
    dropped_msgs: int = 0
    stale_rejected: int = 0
    overlap_proof: Dict[str, str] = field(default_factory=dict)


@dataclass
class TrainingResult:
    strategy: str
    weights: Dict[str, np.ndarray]
    ledgers: Dict[int, MemoryLedger]
    transport_stats: dict
    cursor: DataCursor
    manifests: Dict[int, ShardManifest]
    steps: List[StepRecord]
    handoffs: List[HandoffRecord]
    failures: List[str]
    timeline_events: List[dict]


# --------------------------------------------------------------------------- #
# Rank
# --------------------------------------------------------------------------- #
class Rank(threading.Thread):
    def __init__(self, rank: int, specs: List[ParamSpec],
                 weights: Dict[str, np.ndarray], transport: Transport,
                 ckpt_dir: str, lr: float, beta: float,
                 microbatch_size: int, X: np.ndarray, y: np.ndarray,
                 fatal: Optional[Callable[[str], None]] = None):
        super().__init__(name=f"rank-{rank}", daemon=True)
        self.rank = rank
        self.specs = specs
        self.weights = {k: v.copy() for k, v in weights.items()}
        self.transport = transport
        self.q: "queue.Queue[Message]" = queue.Queue()
        self.ledger = MemoryLedger(rank)
        transport.register(rank, self.q, self.ledger)
        self.ckpt_dir = ckpt_dir
        self.lr, self.beta = lr, beta
        self.microbatch_size = microbatch_size
        self.X, self.y = X, y
        self.fatal = fatal or self._default_fatal

        self.epoch = 0
        self.membership: List[int] = []
        self.target_owner: Dict[str, int] = {}
        self.owned: set = set()
        self.shards: Dict[str, ShardPayload] = {}
        self.committed: set = set()          # "epoch:param" idempotency keys
        self.stale_rejected = 0
        self.stop_flag = False
        self._loss = 0.0
        self.ledger.alloc("weights", sum(s.nbytes() for s in specs), "initial-weights")

    @staticmethod
    def _default_fatal(msg: str) -> None:
        raise RuntimeError(msg)

    # -- messaging ---------------------------------------------------------- #
    def send(self, dst: int, kind: str, payload=None, epoch: Optional[int] = None) -> None:
        # A crashed/replaced rank's endpoint is dead and its thread is being torn
        # down. Exit silently rather than raising through the main loop, which
        # would otherwise record a spurious fatal error for an intentional crash.
        if self.stop_flag or not self.transport.is_alive(self.rank):
            raise RankRetired(self.rank)
        try:
            self.transport.send(Message(self.rank, dst, kind,
                                        self.epoch if epoch is None else epoch,
                                        payload))
        except RuntimeError as exc:
            # TOCTOU: the endpoint passed the liveness check but crashed before
            # the message entered the transport. Treat an intentional crash as a
            # clean retirement instead of a training failure.
            if self.stop_flag or not self.transport.is_alive(self.rank):
                raise RankRetired(self.rank) from exc
            raise

    def recv(self) -> Message:
        # Block on a short poll so a starved thread never raises a spurious
        # timeout. A retired rank (stop_flag set after a handoff) exits its loop
        # silently -- retirement is a normal event, never a fatal error.
        while True:
            try:
                m = self.transport.recv(self.rank, timeout=1.0)
            except queue.Empty:
                if self.stop_flag:
                    raise RankRetired(self.rank)
                continue
            if m.epoch < self.epoch:
                self.stale_rejected += 1
                self.transport.note_stale_rejected(self.rank, m)
                continue
            self.transport.ack_buffer_release(self.rank, m.msg_id)
            return m

    # -- main loop ---------------------------------------------------------- #
    def run(self) -> None:
        try:
            while not self.stop_flag:
                m = self.recv()
                if m.kind == STEP_BEGIN:
                    self._do_step(m)
                elif m.kind == MEMBERSHIP:
                    self._apply_membership(m)
                elif m.kind == HANDOFF_BEGIN:
                    self._handoff_begin(m)
                elif m.kind == SHARD:
                    self._handle_shard(m)
                elif m.kind == SHARD_REQ:
                    self._retransmit(m)
                elif m.kind == WEIGHTS_INSTALL:
                    self._install_weights(m)
        except RankRetired:
            # Normal retirement after a membership change: not a failure.
            return
        except Exception as exc:
            self.fatal(f"rank {self.rank} died: {exc!r}")

    def _apply_membership(self, m: Message) -> None:
        self.epoch = max(self.epoch, m.epoch)
        self.membership = list(m.payload["ranks"])
        self.target_owner = dict(m.payload["target_owner"])
        self.owned = {p for p, o in self.target_owner.items() if o == self.rank}

    def _install_weights(self, m: Message) -> None:
        """Install replicated model weights (used during a handoff)."""
        new_w = m.payload
        self.ledger.alloc("weights", sum(v.nbytes for v in new_w.values()),
                          "weights-handoff-install")
        self.weights = {k: v.copy() for k, v in new_w.items()}

    # -- old-rank side of a handoff ---------------------------------------- #
    def _handoff_begin(self, m: Message) -> None:
        new_epoch = m.epoch
        self.epoch = max(self.epoch, new_epoch)
        target_owner = m.payload["target_owner"]
        new_ranks = list(m.payload["new_ranks"])
        strategy = m.payload["strategy"]
        # 1) Persist the complete shard set BEFORE any network transfer.
        payloads = []
        for name in sorted(self.shards):
            pl = self.shards[name]
            payloads.append(ShardPayload.of(name, pl.shape, pl.momentum, pl.step,
                                            target_owner[name], new_epoch))
        write_rank_shards(self.ckpt_dir, new_epoch, self.rank, payloads)
        self.send(HANDOFF_MGR, SHARD_ACK,
                  {"phase": "ckpt-done", "params": [pl.param for pl in payloads]},
                  epoch=new_epoch)
        # 2) Transfer state.
        if strategy == P2P:
            for pl in payloads:
                self.send(target_owner[pl.param], SHARD, pl, epoch=new_epoch)
        else:
            # Full-copy: each old rank floods EVERY new rank with ALL its state.
            for dst in new_ranks:
                for pl in payloads:
                    self.send(dst, SHARD, pl, epoch=new_epoch)

    def _retransmit(self, m: Message) -> None:
        pl = self.shards.get(m.payload["param"])
        if pl is None:
            return
        # The request carries the destination (the parameter's new owner). The
        # sender of the request is the handoff manager, which only orchestrates:
        # replying to m.src would deliver the shard back to the manager, where no
        # rank ever commits it, so the handoff could never converge.
        dst = m.payload.get("dst")
        if dst is None:
            dst = self.target_owner.get(pl.param, pl.owner)
        self.send(dst, SHARD,
                  ShardPayload.of(pl.param, pl.shape, pl.momentum, pl.step,
                                  self.target_owner.get(pl.param, pl.owner), m.epoch),
                  epoch=m.epoch)

    # -- new-rank side ------------------------------------------------------ #
    def _handle_shard(self, m: Message) -> None:
        pl: ShardPayload = m.payload
        key = f"{pl.epoch}:{pl.param}"
        if key in self.committed:
            self.send(HANDOFF_MGR, SHARD_ACK,
                      {"phase": "shard", "param": pl.param, "dup": True},
                      epoch=pl.epoch)
            return
        if self.target_owner.get(pl.param) != self.rank:
            # full-copy: foreign state is staged then immediately trimmed.
            self.ledger.alloc(f"full-copy:{pl.param}", pl.nbytes(),
                              "full-copy-receipt-foreign")
            self.ledger.free(f"full-copy:{pl.param}", "full-copy-trim-foreign")
            return
        self.committed.add(key)
        self.shards[pl.param] = ShardPayload.of(
            pl.param, pl.shape, pl.momentum, pl.step, self.rank, pl.epoch)
        self.ledger.alloc(f"shard-stage:{pl.param}", pl.nbytes(), "shard-commit")
        self.send(HANDOFF_MGR, SHARD_ACK,
                  {"phase": "shard", "param": pl.param, "dup": False},
                  epoch=pl.epoch)

    # -- one optimizer step ------------------------------------------------- #
    def _do_step(self, m: Message) -> None:
        step = m.payload["step"]
        indices = list(m.payload["indices"])
        batch_marker = f"step{step}-batch-read"
        # Snapshot committed shards BEFORE touching the batch, so any shard that
        # commits while the batch is read / gradients computed is attributable
        # to handoff/batch overlap (the user's core scenario).
        before = set(self.committed)
        # The next batch is read even if shards are still in flight.
        self.ledger.alloc(batch_marker,
                          self.microbatch_size * self.X.shape[1] * DTYPE().itemsize,
                          batch_marker)
        max_idx = int(max(indices))
        if max_idx >= self.X.shape[0]:
            self.fatal(f"rank {self.rank}: batch index {max_idx} exceeds dataset "
                       f"size {self.X.shape[0]} (cursor/data partition mismatch)")
            return
        Xb, yb = self.X[indices], self.y[indices]
        grads, self._loss = forward_backward(self.specs, self.weights, Xb, yb)
        self.ledger.alloc("grads", sum(s.nbytes() for s in self.specs), "grads-compute")
        self.send(COORD, GRADS, {"grads": grads, "indices": indices,
                                 "loss": self._loss})
        self.ledger.free(batch_marker, "batch-consumed")

        while True:
            r = self.recv()
            if r.kind == SHARD:
                self._handle_shard(r)
                continue
            if r.kind == MEMBERSHIP:
                self._apply_membership(r)
                continue
            if r.kind == GRAD_AVG:
                avg = r.payload["grads"]
                break
        commits_during_batch = sorted(set(self.committed) - before)

        # A brand-new rank blocks here until all owned shards have landed.
        self._await_owned_shards()
        self.ledger.alloc("grads_avg", sum(s.nbytes() for s in self.specs),
                          "grads-average-install")
        updates = (momentum_update(self.weights, avg, self.shards,
                                   self.lr, self.beta)
                   if self.owned else {})
        if self.owned:
            owned_bytes = sum(self.shards[p].nbytes() for p in self.owned)
            self.ledger.alloc("opt-momentum", owned_bytes, "optimizer-live")
            self.ledger.alloc("opt-steps", len(self.owned) * 32,
                              "optimizer-step-counters")
            for p in self.owned:
                self.ledger.free(f"shard-stage:{p}", "shard-promoted")
        if updates:
            self.send(COORD, WEIGHTS_SLICE, updates)
        while True:
            r = self.recv()
            if r.kind == SHARD:
                self._handle_shard(r)
                continue
            if r.kind == WEIGHTS_INSTALL:
                self.ledger.alloc("weights",
                                  sum(v.nbytes for v in r.payload.values()),
                                  "weights-install")
                self.weights = {k: v.copy() for k, v in r.payload.items()}
                break
        self.ledger.free("grads", "grads-released")
        self.ledger.free("grads_avg", "grads-avg-released")
        self.send(COORD, STEP_DONE, {
            "indices": indices,
            "steps": {p: self.shards[p].step for p in self.owned if p in self.shards},
            "loss": self._loss,
            "commits_during_batch": commits_during_batch,
        })

    def _await_owned_shards(self) -> None:
        missing = self.owned - set(self.shards)
        if not missing:
            return
        deadline = ProgressDeadline(quiet_s=8.0, hard_s=120.0)
        while missing:
            try:
                r = self.transport.recv(self.rank, timeout=0.2)
            except queue.Empty:
                r = None
            if r is not None:
                if r.epoch < self.epoch:
                    self.stale_rejected += 1
                    self.transport.note_stale_rejected(self.rank, r)
                else:
                    self.transport.ack_buffer_release(self.rank, r.msg_id)
                    if r.kind == SHARD:
                        self._handle_shard(r)
                        deadline.note_progress()
                    elif r.kind == MEMBERSHIP:
                        self._apply_membership(r)
            for p in sorted(missing):
                if p not in self.shards:
                    self.send(HANDOFF_MGR, SHARD_REQ,
                              {"param": p, "dst": self.rank})
            missing = self.owned - set(self.shards)
            if not missing:
                return
            if deadline.expired():
                self.fatal(f"rank {self.rank} never received shards {sorted(missing)}")


# --------------------------------------------------------------------------- #
# Failure plan
# --------------------------------------------------------------------------- #
@dataclass
class FailurePlan:
    drop_one_shard: bool = False
    drop_param: Optional[str] = None
    crash_senders_after_ckpt: List[int] = field(default_factory=list)
    crash_receiver: Optional[int] = None
    crash_receiver_after_acks: int = 1


# --------------------------------------------------------------------------- #
# Handoff manager
# --------------------------------------------------------------------------- #
class HandoffManager(threading.Thread):
    def __init__(self, transport: Transport, specs: List[ParamSpec],
                 ckpt_dir: str, rank_factory: Callable[[int], Rank],
                 on_event: Callable[[str, dict], None],
                 weights_provider: Optional[Callable[[], Dict[str, np.ndarray]]] = None,
                 rank_lookup: Optional[Callable[[int], Optional[Rank]]] = None):
        super().__init__(name="handoff-mgr", daemon=True)
        self.transport = transport
        self.specs = specs
        self.ckpt_dir = ckpt_dir
        self.rank_factory = rank_factory
        self.on_event = on_event
        # Returns the current replicated weights, used to seed a replacement rank.
        self.weights_provider = weights_provider
        # Returns the live Rank object for an id (or None), so a replacement can
        # stop the crashed instance's thread before a same-id rank is rebuilt.
        self.rank_lookup = rank_lookup
        self.q: "queue.Queue[Message]" = queue.Queue()
        # Register on the constructing thread BEFORE any message can be sent,
        # otherwise messages enqueued before run() starts are lost.
        transport.register(HANDOFF_MGR, self.q, MemoryLedger(HANDOFF_MGR))
        self._events: "queue.Queue[Message]" = queue.Queue()
        self.stop_flag = False

    def run(self) -> None:
        while not self.stop_flag:
            try:
                m = self.transport.recv(HANDOFF_MGR, timeout=0.2)
            except queue.Empty:
                continue
            self.transport.ack_buffer_release(HANDOFF_MGR, m.msg_id)
            # Only the two kinds execute() consumes belong in the event queue.
            # Recovery SHARD messages are sourced FROM this manager (its dst is a
            # rank); if one ever lands back here it must be dropped, not enqueued:
            # an unconsumed SHARD would sit in the FIFO forever and starve the
            # real SHARD_ACKs of poll budget until the progress deadline fired.
            if m.kind in (SHARD_ACK, SHARD_REQ):
                self._events.put(m)

    def _poll(self, timeout: float) -> List[Message]:
        """Block until at least one event arrives or ``timeout`` elapses.

        Draining the queue immediately and returning used to spin a tight retry
        loop that flooded the transport with SHARD_REQ messages; blocking on the
        first event keeps the network thread able to make progress.
        """
        out: List[Message] = []
        try:
            out.append(self._events.get(timeout=timeout))
        except queue.Empty:
            return out
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                break
        return out

    def _replace_rank(self, victim: int) -> Rank:
        """Stop the crashed rank's thread, then build and start a same-id rank.

        ``crash()`` only kills the transport endpoint; the Rank thread itself is
        still looping and would otherwise race the replacement (two threads on
        one rank id, with the dead one raising "dead endpoint cannot send").
        """
        old = self.rank_lookup(victim) if self.rank_lookup else None
        if old is not None:
            old.stop_flag = True
            if old.is_alive():
                old.join(timeout=3.0)
        new_rank = self.rank_factory(victim)
        new_rank.start()
        return new_rank

    def execute(self, epoch: int, old_ranks: List[int], new_ranks: List[int],
                strategy: str, target_owner: Dict[str, int],
                plan: FailurePlan, record: HandoffRecord,
                overlap_callback: Optional[Callable[[], None]] = None
                ) -> ShardManifest:
        t = self.transport
        params = [s.name for s in self.specs]
        begin_payload = {"new_ranks": new_ranks, "target_owner": target_owner,
                         "strategy": strategy}

        # 1) Old ranks checkpoint first, then transfer.
        for r in old_ranks:
            if t.is_alive(r):
                t.send(Message(HANDOFF_MGR, r, HANDOFF_BEGIN, epoch, begin_payload))

        # 2) One-shot wire drop for a shard (loss injection).
        dropped = {"n": 0}
        if plan.drop_one_shard:
            pred_param = plan.drop_param

            def rule(msg: Message, pred_param=pred_param) -> bool:
                if (msg.kind == SHARD and msg.epoch == epoch and dropped["n"] == 0
                        and (pred_param is None or msg.payload.param == pred_param)):
                    dropped["n"] = 1
                    record.dropped_msgs += 1
                    return True
                return False

            t.add_drop_rule(rule)

        # 3) Checkpoint barrier: every old rank's shard file must exist.
        ckpt_params: set = set()
        ckpt_deadline = ProgressDeadline(quiet_s=8.0, hard_s=120.0)
        while len(ckpt_params) < len(params) and not ckpt_deadline.expired():
            got = self._poll(0.2)
            progressed = False
            for m in got:
                if m.kind == SHARD_ACK and m.payload.get("phase") == "ckpt-done":
                    ckpt_params.update(m.payload["params"])
                    progressed = True
            if progressed:
                ckpt_deadline.note_progress()
        if len(ckpt_params) != len(params):
            raise TimeoutError("checkpoint barrier incomplete (quiet timeout)")

        # 4) Build the authoritative index from on-disk checkpoints. This is the
        #    recovery source for every later retry.
        index: Dict[str, ShardPayload] = {}
        old_owner_of: Dict[str, int] = {}
        for r in old_ranks:
            if not shard_path(self.ckpt_dir, epoch, r).exists():
                continue
            for pl in read_rank_shards(self.ckpt_dir, epoch, r):
                index[pl.param] = pl
                old_owner_of[pl.param] = r
        if set(index) != set(params):
            raise RuntimeError("checkpoint index missing parameters")

        # 5) Sender crash injection (after checkpoints are durable).
        for r in plan.crash_senders_after_ckpt:
            if t.is_alive(r):
                t.crash(r)
                record.crashed.append(r)
                self.on_event("sender-crash", {"rank": r, "epoch": epoch})

        # 6) Collect per-param commits at new owners. The coordinator owns
        #    delivery: on every retry tick it unconditionally (re)sends every
        #    unacknowledged shard. Commits are idempotent, so duplicates are
        #    harmless and a lost message never depends on a receiver asking.
        #
        # RECEIVER CRASH BEFORE OVERLAP: only when an overlapping batch will run.
        # Do the crash + replacement BEFORE starting that batch, because a rank
        # restarted mid-step never received STEP_BEGIN and could not take part in
        # the optimizer step, so the coordinator would wait on it forever. Doing
        # the replacement first keeps every rank that runs the batch stable; the
        # retry loop below then rebuilds the replacement's shards from the durable
        # checkpoint. When there is no overlapping batch, the in-loop crash block
        # further down handles replacement at the planned ack threshold instead.
        receiver_replaced = False
        if (overlap_callback is not None
                and plan.crash_receiver is not None
                and plan.crash_receiver in new_ranks
                and t.is_alive(plan.crash_receiver)):
            victim = plan.crash_receiver
            # Let the receiver accumulate at least the requested in-flight acks so
            # the scenario genuinely exercises partial-transfer recovery.
            pre_deadline = ProgressDeadline(quiet_s=8.0, hard_s=120.0)
            pre_acked: set = set()
            while (len(pre_acked) < plan.crash_receiver_after_acks
                   and not pre_deadline.expired()):
                for m in self._poll(0.1):
                    if m.kind == SHARD_ACK and m.payload.get("phase") == "shard":
                        pre_acked.add(m.payload["param"])
                        pre_deadline.note_progress()
            t.crash(victim)
            record.crashed.append(victim)
            self.on_event("receiver-crash", {"rank": victim, "epoch": epoch})
            self._replace_rank(victim)
            t.send(Message(HANDOFF_MGR, victim, MEMBERSHIP, epoch,
                           {"ranks": list(new_ranks),
                            "target_owner": target_owner}))
            # A freshly constructed rank holds the *initial* weights. Model
            # weights are replicated, so hand the replacement the current weights
            # before it can compute a batch, otherwise its gradients diverge.
            if self.weights_provider is not None:
                current_w = self.weights_provider()
                t.send(Message(HANDOFF_MGR, victim, WEIGHTS_INSTALL, epoch,
                               {k: v.copy() for k, v in current_w.items()}))
            receiver_replaced = True
            self.on_event("receiver-replaced", {"rank": victim, "epoch": epoch})

        # OVERLAP POINT: checkpoints are durable and the shard transfers are in
        # flight. Run the new membership's first batch on a DEDICATED worker
        # thread so this manager's commit/retry loop keeps running concurrently.
        # That concurrency is the whole point: with shard_extra_latency_s some
        # shards are still streaming while ranks read their next batch, and a
        # dropped shard can still be retransmitted by the loop below instead of
        # deadlocking because the only retransmitter was busy running the batch.
        overlap_error: Optional[BaseException] = None
        overlap_worker: Optional[threading.Thread] = None
        if overlap_callback is not None:
            def _run_overlap() -> None:
                nonlocal overlap_error
                try:
                    overlap_callback()
                except BaseException as exc:  # surfaced after the barrier
                    overlap_error = exc

            overlap_worker = threading.Thread(
                target=_run_overlap, name="overlap-step", daemon=True)
            overlap_worker.start()
        acked: set = set()
        dup_acks = 0
        recovered = 0
        retries_to_live = 0
        retry_interval = max(0.05, self.transport.latency_s * 2)
        deadline = ProgressDeadline(quiet_s=8.0, hard_s=120.0)
        last_retry = 0.0
        while len(acked) < len(params) and not deadline.expired():
            got = self._poll(retry_interval)
            if got:
                deadline.note_progress()
            for m in got:
                if m.kind == SHARD_ACK and m.payload.get("phase") == "shard":
                    if m.payload.get("dup"):
                        dup_acks += 1
                    acked.add(m.payload["param"])
                elif m.kind == SHARD_REQ:
                    # Receiver-side request: answer straight from the durable
                    # checkpoint index.
                    p = m.payload["param"]
                    if p in index and t.is_alive(m.src):
                        t.send(Message(HANDOFF_MGR, m.src, SHARD, epoch, index[p]))
                        recovered += 1
            # Receiver crash + replacement (only when no overlapping batch runs,
            # since the overlap path performs it up above before the batch starts).
            if (not receiver_replaced and plan.crash_receiver is not None
                    and plan.crash_receiver in new_ranks
                    and t.is_alive(plan.crash_receiver)
                    and len(acked) >= plan.crash_receiver_after_acks):
                victim = plan.crash_receiver
                t.crash(victim)
                record.crashed.append(victim)
                self.on_event("receiver-crash", {"rank": victim, "epoch": epoch})
                self._replace_rank(victim)
                t.send(Message(HANDOFF_MGR, victim, MEMBERSHIP, epoch,
                               {"ranks": list(new_ranks),
                                "target_owner": target_owner}))
                # Seed the replacement with the current replicated weights; a
                # freshly built rank otherwise keeps the initial (stale) weights.
                if self.weights_provider is not None:
                    current_w = self.weights_provider()
                    t.send(Message(HANDOFF_MGR, victim, WEIGHTS_INSTALL, epoch,
                                   {k: v.copy() for k, v in current_w.items()}))
                # The replacement starts with NO committed state. Invalidate any
                # acks the crashed instance had already produced for its params,
                # otherwise the retry set would treat them as delivered and never
                # re-stream them, leaving the replacement permanently short.
                victim_params = {p for p, o in target_owner.items()
                                 if o == victim}
                acked.difference_update(victim_params)
                receiver_replaced = True
                self.on_event("receiver-replaced", {"rank": victim, "epoch": epoch})
                deadline.note_progress()
            # Coordinator-driven retry tick for every still-missing parameter.
            now = time.monotonic()
            if now - last_retry < retry_interval:
                continue
            last_retry = now
            for p in params:
                if p in acked:
                    continue
                dst = target_owner[p]
                if not t.is_alive(dst):
                    continue
                old_owner = old_owner_of[p]
                if old_owner in old_ranks and t.is_alive(old_owner):
                    # Ask the live old owner to retransmit its in-memory copy.
                    # Carry the destination so the shard goes to its new owner,
                    # not back to this manager.
                    t.send(Message(HANDOFF_MGR, old_owner, SHARD_REQ,
                                   epoch, {"param": p, "dst": dst}))
                    retries_to_live += 1
                else:
                    # Old owner gone: re-stream from the durable checkpoint.
                    t.send(Message(HANDOFF_MGR, dst, SHARD, epoch, index[p]))
                    recovered += 1

        if len(acked) != len(params):
            if overlap_worker is not None:
                overlap_worker.join(timeout=1.0)
            if overlap_error is not None:
                raise overlap_error
            raise RuntimeError(
                f"handoff epoch {epoch} incomplete: missing "
                f"{sorted(set(params) - acked)}")

        # All shards committed: the overlapping first batch can now finish any
        # tail work and surface a training-side error if one occurred.
        if overlap_worker is not None:
            overlap_worker.join()
            if overlap_error is not None:
                raise overlap_error

        # 7) Manifest from authoritative checkpoint state + new ownership.
        entries = [
            ShardEntry(param=p, shape=index[p].shape, owner=target_owner[p],
                       epoch=epoch, step=index[p].step,
                       checksum=index[p].checksum(), nbytes=index[p].nbytes())
            for p in params
        ]
        manifest = ShardManifest(epoch, list(new_ranks), entries, strategy)
        write_manifest(self.ckpt_dir, manifest)

        # 8) Membership barrier: every new rank now knows the handoff completed.
        for r in new_ranks:
            if t.is_alive(r):
                t.send(Message(HANDOFF_MGR, r, MEMBERSHIP, epoch,
                               {"ranks": list(new_ranks),
                                "target_owner": target_owner}))
        record.recovered_from_ckpt = recovered
        record.retries = retries_to_live + dup_acks + recovered
        record.stale_rejected = t.stats()["stale_rejected"]
        return manifest


# --------------------------------------------------------------------------- #
# Coordinator
# --------------------------------------------------------------------------- #
class Coordinator:
    def __init__(self, specs: List[ParamSpec], init_w: Dict[str, np.ndarray],
                 X: np.ndarray, y: np.ndarray, ckpt_dir: str,
                 microbatch_size: int, lr: float = 0.05, beta: float = 0.9,
                 latency_s: float = 0.005,
                 shard_latency_s: float = 0.0):
        self.specs = specs
        self.init_w = init_w
        self.X, self.y = X, y
        self.ckpt_dir = ckpt_dir
        self.microbatch_size = microbatch_size
        self.lr, self.beta = lr, beta
        self.shard_latency_s = shard_latency_s
        self.transport = Transport(latency_s=latency_s,
                                   shard_extra_latency_s=shard_latency_s)
        self.coord_q: "queue.Queue[Message]" = queue.Queue()
        self.transport.register(COORD, self.coord_q, MemoryLedger(COORD))
        self.ranks: Dict[int, Rank] = {}
        self.hm = HandoffManager(self.transport, specs, ckpt_dir,
                                 self._make_rank, self._record_event,
                                 weights_provider=self._current_weights,
                                 rank_lookup=lambda rid: self.ranks.get(rid))
        self.hm.start()
        self.manifests: Dict[int, ShardManifest] = {}
        self.cursor = DataCursor(global_step=0, microbatch_size=microbatch_size)
        # Step number reset to 0 at every membership epoch; used only to lay out
        # contiguous, non-overlapping sample partitions within an epoch.
        self.epoch_step = 0
        self.step_records: List[StepRecord] = []
        self.handoff_records: List[HandoffRecord] = []
        self.events: List[dict] = []
        self.failure_notes: List[str] = []
        self._exc: Optional[Exception] = None

    def _record_event(self, kind: str, payload: dict) -> None:
        self.events.append({"kind": kind, **payload})

    def _fatal(self, msg: str) -> None:
        self._exc = RuntimeError(msg)

    def _make_rank(self, rank: int) -> Rank:
        r = Rank(rank, self.specs, self.init_w, self.transport, self.ckpt_dir,
                 self.lr, self.beta, self.microbatch_size, self.X, self.y,
                 fatal=self._fatal)
        self.ranks[rank] = r
        return r

    def _current_weights(self) -> Dict[str, np.ndarray]:
        """Current replicated weights from any live rank (weights are identical)."""
        for r in self.ranks.values():
            if self.transport.is_alive(r.rank) and r.weights:
                return r.weights
        return dict(self.init_w)

    def _raise_if_failed(self) -> None:
        if self._exc is not None:
            raise self._exc

    def start_ranks(self, rank_ids: Sequence[int]) -> None:
        epoch = 0
        owner = assign_owners(self.specs, list(rank_ids))
        for rid in rank_ids:
            if rid not in self.ranks:
                self._make_rank(rid).start()
            rank = self.ranks[rid]
            rank.epoch = 0
            rank.membership = list(rank_ids)
            rank.target_owner = dict(owner)
            rank.owned = {p for p, o in owner.items() if o == rid}
            init_payloads = []
            for p in rank.owned:
                spec = next(s for s in self.specs if s.name == p)
                pl = ShardPayload.of(p, spec.shape,
                                     np.zeros(spec.shape, dtype=DTYPE),
                                     0, rid, 0)
                rank.shards[p] = pl
                rank.committed.add(f"0:{p}")
                init_payloads.append(pl)
            # Persist epoch-0 shards so every manifest epoch is fully recoverable
            # from disk, not only epochs that went through a handoff.
            if init_payloads:
                write_rank_shards(self.ckpt_dir, 0, rid, init_payloads)
            owned_bytes = sum(rank.shards[p].nbytes() for p in rank.owned)
            if rank.owned:
                rank.ledger.alloc("opt-momentum", owned_bytes, "initial-optimizer-state")
                rank.ledger.alloc("opt-steps", len(rank.owned) * 32,
                                  "optimizer-step-counters")
            self.transport.send(Message(
                COORD, rid, MEMBERSHIP, epoch,
                {"ranks": list(rank_ids), "target_owner": owner}))
        manifest = self._manifest_from_initial(epoch, list(rank_ids), owner)
        self.manifests[epoch] = manifest
        write_manifest(self.ckpt_dir, manifest)

    def _manifest_from_initial(self, epoch: int, ranks: List[int],
                               owner: Dict[str, int]) -> ShardManifest:
        entries = [
            ShardEntry(s.name, s.shape, owner[s.name], epoch, 0, "init", s.nbytes())
            for s in self.specs
        ]
        return ShardManifest(epoch, ranks, entries, P2P)

    def _refresh_active_manifest(self, epoch: int,
                                 step_snapshot: Dict[str, int]) -> None:
        """Rewrite the active epoch's manifest with current step/checksum state.

        After every optimizer step the owning ranks hold the authoritative
        ``(momentum, step)``; the coordinator mirrors those values into the
        manifest so a checkpoint always reflects the latest applied update.
        """
        manifest = self.manifests[epoch]
        # Persist each owner's current shard set so the durable files match the
        # manifest after every applied update (not only at handoff boundaries).
        owners = sorted({e.owner for e in manifest.entries})
        for owner in owners:
            rank = self.ranks.get(owner)
            if rank is None or not rank.owned:
                continue
            payloads = [
                ShardPayload.of(p, rank.shards[p].shape, rank.shards[p].momentum,
                                rank.shards[p].step, owner, epoch)
                for p in sorted(rank.shards)
            ]
            if payloads:
                write_rank_shards(self.ckpt_dir, epoch, owner, payloads)
        new_entries = []
        for e in manifest.entries:
            owner = e.owner
            rank = self.ranks.get(owner)
            pl = rank.shards.get(e.param) if rank is not None else None
            if pl is not None and e.param in step_snapshot:
                new_entries.append(ShardEntry(
                    param=e.param, shape=e.shape, owner=owner, epoch=epoch,
                    step=pl.step, checksum=pl.checksum(), nbytes=e.nbytes))
            else:
                new_entries.append(e)
        refreshed = ShardManifest(epoch, manifest.ranks, new_entries,
                                  manifest.strategy)
        self.manifests[epoch] = refreshed
        write_manifest(self.ckpt_dir, refreshed)

    @property
    def current_epoch(self) -> int:
        return max(self.manifests)

    def _coord_recv(self) -> Message:
        """Coordinator receive that tolerates thread starvation (no fixed timeout)."""
        deadline = ProgressDeadline(quiet_s=8.0, hard_s=120.0)
        while True:
            try:
                m = self.transport.recv(COORD, timeout=0.2)
                self.transport.ack_buffer_release(COORD, m.msg_id)
                return m
            except queue.Empty:
                if deadline.expired():
                    raise TimeoutError("coordinator: quiet timeout waiting on ranks")

    def run_step(self, membership: List[int]) -> StepRecord:
        self._raise_if_failed()
        step = self.cursor.global_step
        epoch = self.current_epoch
        world = len(membership)
        start = self.epoch_step * world * self.microbatch_size
        partitions = {
            rid: list(range(start + i * self.microbatch_size,
                            start + (i + 1) * self.microbatch_size))
            for i, rid in enumerate(membership)
        }
        for rid in membership:
            self.transport.send(Message(
                COORD, rid, STEP_BEGIN, self.ranks[rid].epoch,
                {"step": step, "indices": partitions[rid]}))

        grad_parts: Dict[int, Dict[str, np.ndarray]] = {}
        losses = []
        while len(grad_parts) < world:
            m = self._coord_recv()
            if m.kind == GRADS:
                grad_parts[m.src] = m.payload["grads"]
                losses.append(m.payload["loss"])
        avg = {s.name: sum(grad_parts[r][s.name] for r in sorted(grad_parts))
               for s in self.specs}

        for rid in membership:
            self.transport.send(Message(
                COORD, rid, GRAD_AVG, self.ranks[rid].epoch, {"grads": avg}))

        manifest = self.manifests[epoch]
        owner_ranks = sorted({manifest.owner_of(s.name) for s in self.specs})
        merged: Dict[str, np.ndarray] = {
            s.name: self.ranks[membership[0]].weights[s.name].copy()
            for s in self.specs}
        got = 0
        while got < len(owner_ranks):
            m = self._coord_recv()
            if m.kind == WEIGHTS_SLICE:
                merged.update(m.payload)
                got += 1
        for rid in membership:
            self.transport.send(Message(
                COORD, rid, WEIGHTS_INSTALL, self.ranks[rid].epoch, merged))

        done = 0
        commits_after_batch: List[str] = []
        step_snapshot: Dict[str, int] = {}
        while done < world:
            m = self._coord_recv()
            if m.kind == STEP_DONE:
                self.cursor.advance(m.src, m.payload["indices"], epoch=epoch)
                commits_after_batch.extend(
                    m.payload.get("commits_during_batch", []))
                step_snapshot.update(m.payload.get("steps", {}))
                done += 1
        self.cursor.global_step += 1
        self.epoch_step += 1
        write_cursor(self.ckpt_dir, self.cursor)
        self._refresh_active_manifest(epoch, step_snapshot)
        rec = StepRecord(step=step, epoch=epoch, world=list(membership),
                         loss=float(np.mean(losses)),
                         indices=list(range(start, start + world * self.microbatch_size)),
                         shard_commits_after_batch=commits_after_batch)
        self.step_records.append(rec)
        self._raise_if_failed()
        return rec

    def handoff(self, old_ranks: List[int], new_ranks: List[int],
                strategy: str, plan: Optional[FailurePlan] = None,
                overlap_step: bool = False) -> HandoffRecord:
        plan = plan or FailurePlan()
        epoch = self.current_epoch + 1
        target_owner = assign_owners(self.specs, new_ranks)
        rec = HandoffRecord(epoch, strategy, list(old_ranks), list(new_ranks))

        # New ranks exist before transfers start and learn their target
        # ownership up front, so shard commits are correctly attributed.
        for rid in new_ranks:
            self._make_rank(rid).start()
        for rid in new_ranks:
            self.transport.send(Message(
                HANDOFF_MGR, rid, MEMBERSHIP, epoch,
                {"ranks": list(new_ranks), "target_owner": target_owner}))

        # CRITICAL: new ranks were constructed with the *initial* weights. A
        # handoff moves optimizer state (momentum/step), but model weights are
        # replicated, so every new rank must also receive the current weights
        # before it can compute a correct forward/backward on the next batch.
        current_weights = next(
            self.ranks[r].weights for r in old_ranks if r in self.ranks)
        for rid in new_ranks:
            self.transport.send(Message(
                HANDOFF_MGR, rid, WEIGHTS_INSTALL, epoch,
                {k: v.copy() for k, v in current_weights.items()}))

        # New membership epoch: sample layout restarts from index 0. Set this up
        # BEFORE the optional overlapping first step so its cursor lands in the
        # right epoch even though the manifest is not yet published.
        self.epoch_step = 0
        self.cursor.start_epoch(epoch)
        self.manifests[epoch] = self._manifest_from_initial(
            epoch, list(new_ranks), target_owner)

        overlap_cb = None
        if overlap_step:
            def overlap_cb() -> None:
                # First batch of the new epoch runs while shards are streaming.
                # The deterministic ledger evidence is collected after the step.
                step_rec = self.run_step(list(new_ranks))
                late_total = 0
                per_rank = {}
                for rid in new_ranks:
                    ledger = self.ranks[rid].ledger
                    labels = [p.label for p in ledger.timeline()]
                    batch_idx = [i for i, l in enumerate(labels)
                                 if "batch-read" in l]
                    commit_idx = [i for i, l in enumerate(labels)
                                  if l == "shard-commit"]
                    if batch_idx and commit_idx:
                        n_late = sum(1 for i in commit_idx
                                     if i > min(batch_idx))
                        per_rank[str(rid)] = n_late
                        late_total += n_late
                rec.overlap_proof = {
                    "ledger_commits_after_batch_read": str(late_total),
                    "per_rank_late_commits": per_rank,
                    "step_record_commits": str(
                        len(step_rec.shard_commits_after_batch)),
                }

        manifest = self.hm.execute(epoch, old_ranks, new_ranks, strategy,
                                   target_owner, plan, rec,
                                   overlap_callback=overlap_cb)
        self.manifests[epoch] = manifest

        # Retire old ranks.
        for r in old_ranks:
            if r in self.ranks:
                self.ranks[r].stop_flag = True
            if self.transport.is_alive(r):
                self.transport.crash(r)
        write_cursor(self.ckpt_dir, self.cursor)
        self.handoff_records.append(rec)
        self._raise_if_failed()
        return rec

    def shutdown(self) -> None:
        # Stop the transport first so every rank blocked on a queue gets woken:
        # a stopped network thread stops delivering and the ranks' 1s recv polls
        # observe stop_flag on the next empty read. Then JOIN every thread --
        # without joins, the many rank/handoff/transport threads created across a
        # long sequential sweep stay alive and contend for the GIL, starving the
        # later scenarios into spurious progress-timeout failures.
        self.hm.stop_flag = True
        for r in list(self.ranks.values()):
            r.stop_flag = True
        self.transport.stop()
        for r in list(self.ranks.values()):
            r.join(timeout=3.0)
        self.hm.join(timeout=3.0)

    def result(self, strategy: str) -> TrainingResult:
        # Report weights from a LIVE member of the current epoch, not the first
        # rank ever created (which may have been retired by a handoff and would
        # still hold stale, pre-handoff weights).
        live_id = next(
            rid for rid in self.manifests[self.current_epoch].ranks
            if rid in self.ranks)
        live = self.ranks[live_id]
        return TrainingResult(
            strategy=strategy,
            weights={k: v.copy() for k, v in live.weights.items()},
            ledgers={rid: r.ledger for rid, r in self.ranks.items()},
            transport_stats=self.transport.stats(),
            cursor=self.cursor,
            manifests=dict(self.manifests),
            steps=list(self.step_records),
            handoffs=list(self.handoff_records),
            failures=list(self.failure_notes),
            timeline_events=list(self.events),
        )


def assign_owners(specs: List[ParamSpec], ranks: Sequence[int]) -> Dict[str, int]:
    """Balanced round-robin: parameter i belongs to ranks[i % len(ranks)]."""
    ranks = list(ranks)
    return {s.name: ranks[i % len(ranks)] for i, s in enumerate(specs)}


# --------------------------------------------------------------------------- #
# Single-process reference runner
# --------------------------------------------------------------------------- #
def run_reference(specs: List[ParamSpec], init_w: Dict[str, np.ndarray],
                  X: np.ndarray, y: np.ndarray,
                  world_schedule: List[Tuple[int, int]],
                  microbatch_size: int, lr: float = 0.05,
                  beta: float = 0.9) -> Dict[str, np.ndarray]:
    """Identical math in one process; ``world_schedule`` mirrors membership epochs.

    Sample layout restarts at index 0 each epoch, matching the sharded
    coordinator's per-epoch ``epoch_step`` partitioning.
    """
    weights = {k: v.copy() for k, v in init_w.items()}
    momentum = {s.name: np.zeros(s.shape, dtype=DTYPE) for s in specs}
    for n_steps, world in world_schedule:
        for epoch_step in range(n_steps):
            start = epoch_step * world * microbatch_size
            grad_acc = None
            for i in range(world):
                idx = list(range(start + i * microbatch_size,
                                 start + (i + 1) * microbatch_size))
                g, _ = forward_backward(specs, weights, X[idx], y[idx])
                grad_acc = g if grad_acc is None else \
                    {k: grad_acc[k] + v for k, v in g.items()}
            for name in sorted(grad_acc):
                momentum[name] = beta * momentum[name] + grad_acc[name]
                weights[name] = weights[name] - lr * momentum[name]
    return weights
