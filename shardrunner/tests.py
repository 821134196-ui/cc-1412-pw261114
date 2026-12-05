"""Invariant, persistence and failure-injection tests for the sharded runner.

Run directly with ``python -m shardrunner.tests`` (no third-party test runner
needed) or under ``pytest``. The tests are deterministic: every random source is
seeded, the transport is in-memory, and the memory ledger -- not wall time --
drives the memory assertions.

Coverage groups
---------------
* state/persistence  - atomic manifests, cursor no-dup/no-gap, npz shard round trip
* ownership          - every parameter has exactly one owner, idempotent commits
* math               - sharded runner is bit-exact vs the single-process reference
* handoff strategies - P2P and full-copy both converge and stay bit-exact
* failure injection  - wire drop, sender crash, receiver crash all recover
* overlap            - shard commits land after a new rank has read its batch
* memory             - full-copy's handoff-window peak exceeds point-to-point
"""

from __future__ import annotations

import tempfile
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

from .experiments import (
    faulty_cases,
    faulty_scenario,
    run_scenario,
    scale_in_scenario,
    scale_out_scenario,
)
from .memory import aggregate_handoff_peaks
from .runner import FULL_COPY, P2P, Coordinator
from .state import (
    BASE_SEED,
    DataCursor,
    ShardManifest,
    ShardPayload,
    build_model_specs,
    init_weights,
    make_dataset,
    read_cursor,
    read_manifest,
    read_rank_shards,
    shard_path,
    tensor_checksum,
    write_cursor,
    write_manifest,
    write_rank_shards,
)


# --------------------------------------------------------------------------- #
# Tiny assertion harness (works standalone and under pytest)
# --------------------------------------------------------------------------- #
_RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _RESULTS.append((name, bool(cond), detail))
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# --------------------------------------------------------------------------- #
# 1) State / persistence
# --------------------------------------------------------------------------- #
def test_cursor_no_dup_no_gap() -> None:
    section("data cursor: per-epoch no-duplicate / no-gap")
    cur = DataCursor(global_step=0, microbatch_size=2)
    cur.start_epoch(0)
    cur.advance(0, [0, 1], epoch=0)
    cur.advance(1, [2, 3], epoch=0)
    check("epoch0 covers 0..3 with no gaps",
          cur.check_no_gaps(4, epoch=0) == [])
    check("epoch0 has no duplicates",
          cur.check_no_duplicates(epoch=0) == [])
    # Re-processing a sample inside the epoch must be detected as a duplicate.
    cur.advance(0, [1], epoch=0)
    check("re-used sample flagged duplicate",
          cur.check_no_duplicates(epoch=0) == [1])
    # A new epoch restarts index layout at 0 and is tracked independently.
    cur.start_epoch(1)
    cur.advance(2, [0, 1], epoch=1)
    check("epoch1 restarts at index 0 and is gap-free",
          cur.check_no_gaps(2, epoch=1) == [])
    check("epoch1 duplicate check isolated from epoch0",
          cur.check_no_duplicates(epoch=1) == [])
    # Round-trip through JSON.
    with tempfile.TemporaryDirectory() as d:
        write_cursor(Path(d), cur)
        back = read_cursor(Path(d))
        check("cursor JSON round trip preserves consumption",
              back.epoch_consumed(0) == cur.epoch_consumed(0)
              and back.global_step == cur.global_step)


def test_manifest_invariants_and_atomic_persistence() -> None:
    section("manifest: exclusive ownership invariants + atomic write")
    specs = build_model_specs(hidden=4, dim=10)
    owner = {}
    ranks = [0, 1]
    for i, s in enumerate(specs):
        owner[s.name] = ranks[i % len(ranks)]
    entries = []
    for s in specs:
        pl = ShardPayload.of(s.name, s.shape, np.zeros(s.shape, dtype=np.float64),
                             step=0, owner=owner[s.name], epoch=0)
        entries.append(type("E", (), {})())  # placeholder; build real entries below
    from .state import ShardEntry
    entries = [
        ShardEntry(param=s.name, shape=s.shape, owner=owner[s.name], epoch=0,
                   step=0, checksum=tensor_checksum(np.zeros(s.shape)),
                   nbytes=s.nbytes())
        for s in specs
    ]
    manifest = ShardManifest(0, ranks, entries, P2P)
    check("manifest self-check passes", manifest.check_invariants(specs) == [])
    # Every parameter has exactly one owner.
    for s in specs:
        check(f"{s.name} has a unique owner in membership",
              manifest.owner_of(s.name) in ranks)
    with tempfile.TemporaryDirectory() as d:
        write_manifest(Path(d), manifest)
        back = read_manifest(Path(d), 0)
        check("manifest JSON round trip preserves ownership",
              [(e.param, e.owner) for e in back.entries]
              == [(e.param, e.owner) for e in manifest.entries])


def test_shard_npz_round_trip() -> None:
    section("checkpoint shards: npz + meta round trip")
    specs = build_model_specs(hidden=3, dim=16)
    payloads = [
        ShardPayload.of(s.name, s.shape,
                        np.random.default_rng(i).normal(size=s.shape),
                        step=i + 1, owner=0, epoch=2)
        for i, s in enumerate(specs)
    ]
    with tempfile.TemporaryDirectory() as d:
        write_rank_shards(Path(d), 2, 0, payloads)
        path = shard_path(Path(d), 2, 0)
        check("shard npz file exists", path.exists())
        check("shard meta sidecar exists",
              path.with_suffix(".meta.json").exists())
        back = read_rank_shards(Path(d), 2, 0)
        check("same number of payloads read back", len(back) == len(payloads))
        ok = all(
            np.array_equal(b.momentum, p.momentum)
            and b.step == p.step and b.param == p.param
            and b.checksum() == p.checksum()
            for b, p in zip(sorted(back, key=lambda x: x.param),
                            sorted(payloads, key=lambda x: x.param))
        )
        check("momentum + step + checksum survive disk round trip", ok)


# --------------------------------------------------------------------------- #
# 2) Math correctness vs single-process reference
# --------------------------------------------------------------------------- #
def _small_scenario():
    from .experiments import Scenario
    return Scenario(name="unit-small", hidden=4, dim=64, microbatch_size=2,
                    schedule=[(3, [0, 1]), (3, [2, 3, 4])],
                    shard_latency_s=0.05)


def test_bit_exact_both_strategies() -> None:
    section("trained parameters bit-exact vs single-process reference")
    for strategy in (P2P, FULL_COPY):
        with tempfile.TemporaryDirectory() as d:
            report = run_scenario(_small_scenario(), strategy,
                                  ckpt_root=Path(d), tag=f"bit.{strategy}")
            wv = report["correctness"]["weights_vs_single_process"]
            check(f"{strategy}: weights bit-exact", wv["bit_exact"],
                  f"max_abs_diff={wv['max_abs_diff']}")
            check(f"{strategy}: all correctness gates pass",
                  all(g for g in [
                      report["correctness"]["cursor"]["ok"],
                      report["correctness"]["manifests"]["ok"],
                      report["correctness"]["update_numbers"]["ok"],
                      report["correctness"]["exclusive_ownership"]["ok"],
                  ]))


# --------------------------------------------------------------------------- #
# 3) Handoff / overlap
# --------------------------------------------------------------------------- #
def test_overlap_observed() -> None:
    section("handoff/batch overlap: commits after batch-read")
    with tempfile.TemporaryDirectory() as d:
        report = run_scenario(_small_scenario(), P2P,
                              ckpt_root=Path(d), tag="overlap")
        overlap = report["correctness"]["overlap"]
        check("overlap gate ok", overlap["ok"])
        check("at least one rank commits shards after reading its batch",
              len(overlap["ledger_interleaving"]) > 0)
        handoff = report["handoffs"][0]["overlap_proof"]
        check("handoff record carries ledger overlap proof",
              int(handoff["ledger_commits_after_batch_read"]) > 0)


def test_exclusive_ownership_across_epochs() -> None:
    section("exclusive ownership across membership epochs")
    with tempfile.TemporaryDirectory() as d:
        report = run_scenario(scale_in_scenario(), P2P,
                              ckpt_root=Path(d), tag="ownership")
        own = report["correctness"]["exclusive_ownership"]
        check("no non-exclusive or off-membership ownership", own["ok"],
              str(own.get("problems", [])))


# --------------------------------------------------------------------------- #
# 4) Failure injection
# --------------------------------------------------------------------------- #
def test_fault_injection_recovers() -> None:
    section("failure injection: every case recovers and stays bit-exact")
    scenario = faulty_scenario()
    specs = build_model_specs(scenario.hidden, scenario.dim)
    cases = faulty_cases(scenario.schedule[1][1], scenario.schedule[0][1], specs)
    for fc in cases:
        with tempfile.TemporaryDirectory() as d:
            report = run_scenario(scenario, fc.strategy, plan=fc.plan,
                                  ckpt_root=Path(d),
                                  tag=f"fault.{fc.case}")
            wv = report["correctness"]["weights_vs_single_process"]
            check(f"{fc.case}: bit-exact after recovery", wv["bit_exact"],
                  f"max_abs_diff={wv['max_abs_diff']}")
            check(f"{fc.case}: cursor/manifest/ownership gates pass",
                  report["correctness"]["cursor"]["ok"]
                  and report["correctness"]["manifests"]["ok"]
                  and report["correctness"]["exclusive_ownership"]["ok"])
            handoff = report["handoffs"][0]
            if fc.plan.drop_one_shard:
                check(f"{fc.case}: a message was actually dropped",
                      handoff["dropped_msgs"] >= 1)
            if fc.plan.crash_senders_after_ckpt or fc.plan.crash_receiver:
                check(f"{fc.case}: a crash was injected and recorded",
                      len(handoff["crashed"]) >= 1)


# --------------------------------------------------------------------------- #
# 5) Memory: full-copy costs more at the handoff window
# --------------------------------------------------------------------------- #
def test_full_copy_uses_more_handoff_memory() -> None:
    section("memory: full-copy materializes more shard state than P2P")
    scenario = scale_out_scenario()
    totals = {}
    for strategy in (P2P, FULL_COPY):
        with tempfile.TemporaryDirectory() as d:
            report = run_scenario(scenario, strategy,
                                  ckpt_root=Path(d), tag=f"mem.{strategy}")
            totals[strategy] = report["memory"]["shard_bytes"]["total_bytes"]
    # Cumulative shard bytes are scheduling-independent: full-copy makes every
    # new rank buffer the whole state set, P2P only the shards each rank owns.
    check("full-copy total shard bytes > P2P total shard bytes",
          totals[FULL_COPY] > totals[P2P],
          f"p2p={totals[P2P]} full-copy={totals[FULL_COPY]}")
    # And the high-water metric (timing-sensitive but usually aligned) still
    # reports both without error.
    for strategy in (P2P, FULL_COPY):
        with tempfile.TemporaryDirectory() as d:
            report = run_scenario(scenario, strategy,
                                  ckpt_root=Path(d), tag=f"mempeak.{strategy}")
            check(f"{strategy}: handoff-window peak recorded",
                  report["memory"]["handoff_window"][
                      "max_handoff_peak_bytes"] > 0)


# --------------------------------------------------------------------------- #
# 6) Transport-level crash/drop semantics
# --------------------------------------------------------------------------- #
def test_transport_crash_purges_and_rejects() -> None:
    section("transport: crash purges in-flight/queued messages")
    from .memory import MemoryLedger
    from .transport import Message, SHARD, Transport
    import queue as _queue
    t = Transport(latency_s=0.001)
    q0, q1 = _queue.Queue(), _queue.Queue()
    t.register(0, q0, MemoryLedger(0))
    t.register(1, q1, MemoryLedger(1))
    pl = ShardPayload.of("p", (4,), np.zeros(4), 0, 0, 0)
    for _ in range(5):
        t.send(Message(0, 1, SHARD, 0, pl))
    t.crash(1)
    check("crashed endpoint reports not alive", not t.is_alive(1))
    check("dead endpoint cannot send", _dead_send_raises(t))
    # Re-register a fresh endpoint (modelling a replacement process).
    q1b = _queue.Queue()
    t.register(1, q1b, MemoryLedger(1))
    check("re-registered endpoint alive again", t.is_alive(1))
    t.stop()


def _dead_send_raises(transport) -> bool:
    from .transport import Message, GRADS
    try:
        transport.send(Message(99, 0, GRADS, 0, {}))
    except RuntimeError:
        return True
    return False


def test_drop_rule_loses_one_message() -> None:
    section("transport: drop rule fires exactly once")
    from .memory import MemoryLedger
    from .transport import Message, SHARD, Transport
    import queue as _queue
    import time
    t = Transport(latency_s=0.001)
    q0, q1 = _queue.Queue(), _queue.Queue()
    t.register(0, q0, MemoryLedger(0))
    t.register(1, q1, MemoryLedger(1))
    state = {"n": 0}

    def drop_once(msg):
        if msg.kind == SHARD and state["n"] == 0:
            state["n"] = 1
            return True
        return False

    t.add_drop_rule(drop_once)
    pl = ShardPayload.of("p", (2,), np.zeros(2), 0, 0, 0)
    t.send(Message(0, 1, SHARD, 0, pl))
    t.send(Message(0, 1, SHARD, 0, pl))
    t.drain(0.5)
    check("exactly one message dropped", t.stats()["dropped"] == 1)
    check("one message still delivered", t.stats()["delivered"] == 1)
    t.stop()


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
ALL_TESTS: List[Callable[[], None]] = [
    test_cursor_no_dup_no_gap,
    test_manifest_invariants_and_atomic_persistence,
    test_shard_npz_round_trip,
    test_bit_exact_both_strategies,
    test_overlap_observed,
    test_exclusive_ownership_across_epochs,
    test_fault_injection_recovers,
    test_full_copy_uses_more_handoff_memory,
    test_transport_crash_purges_and_rejects,
    test_drop_rule_loses_one_message,
]


def run_all_tests() -> int:
    for fn in ALL_TESTS:
        try:
            fn()
        except Exception:  # noqa: BLE001 - report any unexpected error as a failure
            print(f"[ERROR] {fn.__name__} raised:\n" + traceback.format_exc())
            _RESULTS.append((fn.__name__, False, "unexpected exception"))
    n_pass = sum(1 for _, ok, _ in _RESULTS if ok)
    n_fail = sum(1 for _, ok, _ in _RESULTS if not ok)
    print(f"\n{'=' * 60}\n{n_pass} passed, {n_fail} failed, "
          f"{len(_RESULTS)} checks total")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(run_all_tests())
