"""Scenario definitions, verification, memory measurement and reporting."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .memory import (
    aggregate_peaks,
    aggregate_handoff_peaks,
    aggregate_shard_bytes,
)
from .runner import (
    FULL_COPY,
    P2P,
    Coordinator,
    FailurePlan,
    assign_owners,
    run_reference,
)
from .state import (
    DTYPE,
    ShardManifest,
    ShardPayload,
    build_model_specs,
    init_weights,
    make_dataset,
    read_cursor,
    read_manifest,
    read_rank_shards,
    tensor_checksum,
)

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
@dataclass
class Scenario:
    name: str
    hidden: int
    dim: int
    microbatch_size: int
    schedule: List[Tuple[int, List[int]]]   # (n_steps, rank_ids) per epoch
    lr: float = 0.05
    beta: float = 0.9
    latency_s: float = 0.005
    # Extra one-way delay for SHARD transfers; large enough that some shards
    # are still in flight when the new membership reads its first batch.
    shard_latency_s: float = 0.0
    description: str = ""

    @property
    def total_steps(self) -> int:
        return sum(n for n, _ in self.schedule)

    @property
    def samples_needed(self) -> int:
        total = 0
        step = 0
        for n_steps, ranks in self.schedule:
            total += n_steps * len(ranks) * self.microbatch_size
            step += n_steps
        return total

    def world_schedule(self) -> List[Tuple[int, int]]:
        return [(n, len(ranks)) for n, ranks in self.schedule]


@dataclass
class FaultyCase:
    case: str
    strategy: str
    plan: FailurePlan
    description: str


def scale_out_scenario() -> Scenario:
    return Scenario(
        name="scale_out_2to4",
        hidden=6, dim=200_000, microbatch_size=4,
        schedule=[(4, [0, 1]), (4, [2, 3, 4, 5])],
        # Large state transfer: shards keep streaming while the first new-epoch
        # batch is already being read, exercising handoff/batch overlap.
        shard_latency_s=0.15,
        description="grow membership 2 -> 4 ranks; every momentum/step pair migrates",
    )


def scale_in_scenario() -> Scenario:
    return Scenario(
        name="scale_in_4to2",
        hidden=6, dim=200_000, microbatch_size=4,
        schedule=[(3, [0, 1, 2, 3]), (3, [4, 5]), (2, [6, 7])],
        description="shrink 4 -> 2 ranks then 2 -> 2 with fresh rank ids",
    )


def faulty_scenario() -> Scenario:
    s = scale_out_scenario()
    s.name = "faulty_2to4"
    s.description = "scale-out with injected handoff failures"
    return s


def faulty_cases(new_ranks: List[int], old_ranks: List[int],
                 specs) -> List[FaultyCase]:
    big_param = next(s.name for s in specs if s.shape[0] >= 100_000)
    return [
        FaultyCase("wire_drop", P2P,
                   FailurePlan(drop_one_shard=True, drop_param=big_param),
                   "one shard message lost on the wire; coordinator retries"),
        FaultyCase("sender_crash", P2P,
                   FailurePlan(crash_senders_after_ckpt=[old_ranks[0]]),
                   "sender crashes after durable checkpoint; state recovered from disk"),
        FaultyCase("receiver_crash", P2P,
                   FailurePlan(crash_receiver=new_ranks[0],
                               crash_receiver_after_acks=2),
                   "receiver crashes mid-handoff; replacement rebuilds from checkpoint"),
        FaultyCase("full_copy_wire_drop", FULL_COPY,
                   FailurePlan(drop_one_shard=True, drop_param=big_param),
                   "full-copy strategy with one lost message"),
    ]


# --------------------------------------------------------------------------- #
# Run one scenario
# --------------------------------------------------------------------------- #
def run_scenario(scenario: Scenario, strategy: str,
                 plan: Optional[FailurePlan] = None,
                 ckpt_root: Optional[Path] = None,
                 tag: Optional[str] = None) -> dict:
    ckpt_root = ckpt_root or RUNS_DIR
    tag = tag or f"{scenario.name}.{strategy}"
    ckpt_dir = Path(ckpt_root) / tag
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True)

    specs = build_model_specs(scenario.hidden, scenario.dim)
    weights0 = init_weights(specs)
    X, y = make_dataset(scenario.samples_needed, scenario.dim)

    coord = Coordinator(specs, weights0, X, y, str(ckpt_dir),
                        scenario.microbatch_size, scenario.lr, scenario.beta,
                        latency_s=scenario.latency_s,
                        shard_latency_s=scenario.shard_latency_s)
    try:
        first_ranks = scenario.schedule[0][1]
        coord.start_ranks(first_ranks)
        step_idx = 0
        handoff_no = 0
        for epoch_i, (n_steps, ranks) in enumerate(scenario.schedule):
            steps_done_in_epoch = 0
            if epoch_i > 0:
                prev_ranks = scenario.schedule[epoch_i - 1][1]
                use_plan = None
                if plan is not None and handoff_no == 0:
                    use_plan = plan
                # Overlap the new epoch's first batch with the streaming shard
                # transfer when the scenario requests it. A receiver-crash plan
                # is the exception: it restarts a rank mid-handoff, so the
                # crash + replacement + rebuild must finish as a clean barrier
                # before any optimizer step runs (a rank replaced mid-step never
                # saw STEP_BEGIN and could not participate). That scenario still
                # proves checkpoint recovery; the others prove batch overlap.
                receiver_will_crash = bool(
                    use_plan is not None and use_plan.crash_receiver is not None)
                do_overlap = (scenario.shard_latency_s > 0
                              and n_steps > 0 and not receiver_will_crash)
                coord.handoff(prev_ranks, ranks, strategy, use_plan,
                              overlap_step=do_overlap)
                handoff_no += 1
                if do_overlap:
                    steps_done_in_epoch += 1
                    step_idx += 1
            for _ in range(n_steps - steps_done_in_epoch):
                coord.run_step(ranks)
                step_idx += 1
        result = coord.result(strategy)
    finally:
        coord.shutdown()

    ref_weights = run_reference(specs, weights0, X, y,
                                scenario.world_schedule(),
                                scenario.microbatch_size, scenario.lr, scenario.beta)
    report = build_report(scenario, strategy, result, ref_weights, ckpt_dir,
                          plan=plan)
    (ckpt_dir / "report.json").write_text(json.dumps(report, indent=2,
                                                      sort_keys=True))
    return report


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verify_weights(actual: Dict[str, np.ndarray],
                   reference: Dict[str, np.ndarray]) -> dict:
    out = {"bit_exact": True, "max_abs_diff": 0.0, "mismatched": []}
    for k in sorted(reference):
        if not np.array_equal(actual[k], reference[k]):
            out["bit_exact"] = False
            d = float(np.max(np.abs(actual[k] - reference[k])))
            out["max_abs_diff"] = max(out["max_abs_diff"], d)
            if not np.allclose(actual[k], reference[k], rtol=1e-10, atol=1e-10):
                out["mismatched"].append(k)
    return out


def verify_cursor(cursor, scenario: "Scenario") -> dict:
    """Per-epoch check: within each membership epoch no sample is reused/skipped."""
    per_epoch = []
    all_ok = True
    total = 0
    for ep, (n_steps, ranks) in enumerate(scenario.schedule):
        expected = n_steps * len(ranks) * scenario.microbatch_size
        consumed = cursor.epoch_consumed(ep)
        dups = cursor.check_no_duplicates(epoch=ep)
        gaps = cursor.check_no_gaps(expected, epoch=ep)
        ok = not dups and not gaps and len(consumed) == expected
        all_ok = all_ok and ok
        total += len(consumed)
        per_epoch.append({
            "epoch": ep,
            "consumed": len(consumed),
            "expected": expected,
            "duplicates": dups[:10],
            "gaps": gaps[:10],
            "ok": ok,
        })
    return {
        "global_step": cursor.global_step,
        "expected_global_step": scenario.total_steps,
        "consumed_count": total,
        "expected_count": scenario.samples_needed,
        "per_epoch": per_epoch,
        "ok": all_ok and cursor.global_step == scenario.total_steps
        and total == scenario.samples_needed,
    }


def verify_manifests(scenario: Scenario, ckpt_dir: Path) -> dict:
    specs = build_model_specs(scenario.hidden, scenario.dim)
    out = {"epochs": [], "invariant_problems": []}
    for epoch in range(len(scenario.schedule)):
        m = read_manifest(ckpt_dir, epoch)
        problems = m.check_invariants(specs)
        out["invariant_problems"].extend([f"epoch{epoch}: {p}" for p in problems])
        # Cross-check every entry against the durable shard file. The manifest
        # names the authoritative owner; check that file FIRST and only fall
        # back to other rank files (old owners retain a handoff copy) if the
        # declared owner's file is absent, so a stale old-owner copy can never
        # shadow the authoritative one.
        ckpt_mismatch = []
        all_rank_ids = sorted({r for _, ranks in scenario.schedule for r in ranks})
        for e in m.entries:
            pl = None
            candidates = [e.owner] + [r for r in all_rank_ids if r != e.owner]
            for cand_owner in candidates:
                try:
                    for x in read_rank_shards(ckpt_dir, epoch, cand_owner):
                        if x.param == e.param:
                            pl = x
                            break
                except (FileNotFoundError, KeyError):
                    continue
                if pl is not None:
                    break
            if pl is None:
                ckpt_mismatch.append(f"{e.param}: no shard file")
                continue
            if pl.step != e.step or pl.checksum() != e.checksum:
                ckpt_mismatch.append(
                    f"{e.param}: manifest/checkpoint mismatch "
                    f"(manifest step {e.step} vs file step {pl.step})")
        out["epochs"].append({
            "epoch": epoch,
            "ranks": m.ranks,
            "n_entries": len(m.entries),
            "owners": sorted({e.owner for e in m.entries}),
            "checkpoint_mismatch": ckpt_mismatch,
            "total_state_nbytes": m.total_state_nbytes(),
        })
    out["ok"] = not out["invariant_problems"] and all(
        not e["checkpoint_mismatch"] for e in out["epochs"])
    return out


def verify_update_numbers(scenario: Scenario, ckpt_dir: Path) -> dict:
    """Every parameter's update-sequence number must equal global steps done."""
    last_epoch = len(scenario.schedule) - 1
    manifest = read_manifest(ckpt_dir, last_epoch)
    steps_done = scenario.total_steps
    bad = []
    for e in manifest.entries:
        if e.step != steps_done:
            bad.append({"param": e.param, "step": e.step,
                        "expected": steps_done})
    return {"expected_step": steps_done, "bad": bad, "ok": not bad}


def verify_overlap(result) -> dict:
    """Prove new ranks read their next batch before all shards had committed.

    Evidence 1: the first post-handoff StepRecord lists shard commits that
    landed while the batch/grad pipeline was running.
    Evidence 2: ledger timelines show shard-commit events interleaved with the
    batch-read allocation rather than all preceding it.
    """
    post = [s for s in result.steps
            if s.shard_commits_after_batch]
    interleaved = []
    for s in post:
        interleaved.append({"step": s.step,
                            "commits_during_batch": s.shard_commits_after_batch})
    ledger_evidence = []
    for rid, ledger in result.ledgers.items():
        labels = [p.label for p in ledger.timeline()]
        batch_idx = [i for i, l in enumerate(labels) if "batch-read" in l]
        commit_idx = [i for i, l in enumerate(labels) if l == "shard-commit"]
        if batch_idx and commit_idx:
            first_batch = min(batch_idx)
            late = [i for i in commit_idx if i > first_batch]
            if late:
                ledger_evidence.append({"rank": rid,
                                        "batch_event": first_batch,
                                        "commits_after_batch_read": len(late)})
    return {
        "step_records_with_interleaving": interleaved,
        "ledger_interleaving": ledger_evidence,
        "ok": bool(interleaved or ledger_evidence),
    }


def verify_ownership_exclusive(result) -> dict:
    """At every epoch, each parameter has exactly one owner among live ranks."""
    problems = []
    for epoch, m in result.manifests.items():
        counts: Dict[str, int] = {}
        for e in m.entries:
            counts[e.param] = counts.get(e.param, 0) + 1
            if e.owner not in m.ranks:
                problems.append(f"epoch{epoch}: {e.param} owner {e.owner} not a member")
        dups = [p for p, c in counts.items() if c != 1]
        if dups:
            problems.append(f"epoch{epoch}: non-exclusive ownership for {dups}")
    return {"ok": not problems, "problems": problems}


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #
def build_report(scenario: Scenario, strategy: str, result, ref_weights,
                 ckpt_dir: Path, plan: Optional[FailurePlan] = None) -> dict:
    mem = aggregate_peaks(result.ledgers)
    # Overlap is only exercised when shard transfers are deliberately delayed
    # AND no receiver-crash plan forces a non-overlapping recovery barrier.
    receiver_crash = plan is not None and plan.crash_receiver is not None
    overlap_expected = (scenario.shard_latency_s > 0
                        and len(result.handoffs) > 0 and not receiver_crash)
    return {
        "scenario": scenario.name,
        "strategy": strategy,
        "description": scenario.description,
        "failure": dataclasses.asdict(plan) if plan else None,
        "overlap_expected": overlap_expected,
        "correctness": {
            "weights_vs_single_process": verify_weights(result.weights, ref_weights),
            "cursor": verify_cursor(result.cursor, scenario),
            "manifests": verify_manifests(scenario, ckpt_dir),
            "update_numbers": verify_update_numbers(scenario, ckpt_dir),
            "overlap": verify_overlap(result),
            "exclusive_ownership": verify_ownership_exclusive(result),
        },
        "memory": {
            "ledger": mem,
            "handoff_window": aggregate_handoff_peaks(result.ledgers),
            # Deterministic, scheduling-independent measure of how much
            # optimizer state each strategy makes a rank materialize.
            "shard_bytes": aggregate_shard_bytes(result.ledgers),
            "unit": "bytes",
        },
        "transport": result.transport_stats,
        "handoffs": [dataclasses.asdict(h) for h in result.handoffs],
        "steps": [dataclasses.asdict(s) for s in result.steps],
        "events": result.timeline_events,
        "checkpoint_dir": str(ckpt_dir),
    }


def overall_ok(report: dict) -> bool:
    c = report["correctness"]
    return all([
        c["weights_vs_single_process"]["bit_exact"],
        c["cursor"]["ok"],
        c["manifests"]["ok"],
        c["update_numbers"]["ok"],
        c["exclusive_ownership"]["ok"],
        # overlap gate only counts when the scenario actually requested overlap
        (c["overlap"]["ok"] if report.get("overlap_expected") else True),
    ])


# --------------------------------------------------------------------------- #
# Subprocess RSS cross-check
# --------------------------------------------------------------------------- #
def _rss_worker(scenario_name: str, strategy: str) -> None:
    """Child entry: run one scenario then print this process's peak RSS (KiB)
    and the deterministic handoff-window ledger peak (bytes), one per line."""
    import json
    import resource
    import sys
    factories = {"scale_out": scale_out_scenario,
                 "scale_in": scale_in_scenario}
    scenario = factories[scenario_name]()
    report = run_scenario(scenario, strategy,
                          tag=f"rss.{scenario.name}.{strategy}")
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    handoff_peak = report["memory"].get(
        "handoff_window", {}).get("max_handoff_peak_bytes", 0)
    overall_peak = report["memory"]["ledger"]["max_peak_bytes"]
    print(json.dumps({"ru_maxrss_kb": peak_kb,
                      "handoff_peak_bytes": handoff_peak,
                      "overall_peak_bytes": overall_peak}))
    sys.stdout.flush()


def rss_cross_check(scenario: Scenario, strategy: str,
                    plan: Optional[FailurePlan] = None) -> dict:
    """Measure peak RSS in a FRESH subprocess for one strategy.

    ``ru_maxrss`` is a process-lifetime high-water mark and never decreases, so
    running both strategies in one process makes the second read 0. Each strategy
    is instead measured in its own child process, whose peak RSS is independent.
    The child also reports its own ledger peaks, so the RSS and ledger numbers in
    the table come from the same run and are internally consistent. The
    deterministic ledger remains the primary metric; this is the OS cross-check.
    """
    import json
    import subprocess
    import sys
    name = ("scale_out" if scenario.name.startswith("scale_out")
            else "scale_in")
    proc = subprocess.run(
        [sys.executable, "-c",
         "from shardrunner.experiments import _rss_worker;"
         f"_rss_worker({name!r}, {strategy!r})"],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"RSS worker failed: {proc.stderr[-500:]}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "strategy": strategy,
        "ru_maxrss_kb": out["ru_maxrss_kb"],
        "ru_maxrss_mib": out["ru_maxrss_kb"] / 1024,
        "ledger_peak_bytes": out["overall_peak_bytes"],
        "ledger_handoff_peak_bytes": out["handoff_peak_bytes"],
        "ledger_peak_rank": -1,
    }


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def _mb(n: int) -> float:
    return n / (1024 * 1024)


def render_markdown(reports: List[dict], rss_rows: List[dict]) -> str:
    lines = ["# Sharded optimizer-state handoff experiment report", ""]
    for r in reports:
        c = r["correctness"]
        mem = r["memory"]["ledger"]
        t = r["transport"]
        lines.append(f"## {r['scenario']} — {r['strategy']}"
                     + (f" — failure: {r['failure']}" if r["failure"] else ""))
        lines.append(f"_{r['description']}_")
        lines.append("")
        lines.append("### Correctness (vs single-process reference)")
        wv = c["weights_vs_single_process"]
        lines.append(f"- trained parameters bit-exact vs reference: **{wv['bit_exact']}**"
                     + ("" if wv["bit_exact"] else
                        f" (max abs diff {wv['max_abs_diff']:.2e}, bad {wv['mismatched']})"))
        dup_total = sum(len(e["duplicates"]) for e in c["cursor"]["per_epoch"])
        gap_total = sum(len(e["gaps"]) for e in c["cursor"]["per_epoch"])
        lines.append(f"- data cursor: {c['cursor']['consumed_count']}/"
                     f"{c['cursor']['expected_count']} samples, "
                     f"duplicates={dup_total}, "
                     f"gaps={gap_total}, ok=**{c['cursor']['ok']}**")
        lines.append(f"- manifest invariants + checkpoint cross-check: **{c['manifests']['ok']}**")
        lines.append(f"- update-sequence numbers all = {c['update_numbers']['expected_step']}: "
                     f"**{c['update_numbers']['ok']}**")
        lines.append(f"- exclusive parameter ownership every epoch: "
                     f"**{c['exclusive_ownership']['ok']}**")
        lines.append(f"- batch/shard overlap observed: **{c['overlap']['ok']}** "
                     f"({len(c['overlap']['ledger_interleaving'])} ranks with commits "
                     f"after batch-read)")
        lines.append("")
        lines.append("### Peak memory (deterministic ledger)")
        lines.append(f"- max per-rank peak: **{_mb(mem['max_peak_bytes']):.2f} MiB** "
                     f"(rank {mem['max_peak_rank']}, at `{mem['max_peak_label']}`)")
        for rid, v in mem["per_rank"].items():
            lines.append(f"  - rank {rid}: peak {_mb(v['peak']):.2f} MiB "
                         f"(`{v['peak_label']}`), end {_mb(v['end']):.2f} MiB")
        lines.append(f"- sum of per-rank peaks: {_mb(mem['sum_peak_bytes']):.2f} MiB")
        hw = r["memory"].get("handoff_window")
        if hw:
            lines.append(
                f"- **handoff-window peak** (state-transfer footprint, the metric "
                f"that separates the two strategies): **"
                f"{_mb(hw['max_handoff_peak_bytes']):.2f} MiB** "
                f"(rank {hw['max_handoff_peak_rank']}, "
                f"`{hw['max_handoff_peak_label']}`)")
        sb = r["memory"].get("shard_bytes")
        if sb:
            lines.append(
                f"- **cumulative optimizer-state bytes materialized** "
                f"(scheduling-independent): total **"
                f"{_mb(sb['total_bytes']):.2f} MiB**, max per rank "
                f"{_mb(sb['max_per_rank_bytes']):.2f} MiB (rank {sb['max_rank']})")
        lines.append("")
        lines.append("### Transport")
        lines.append(f"- sent {t['sent_bytes']} B / delivered {t['delivered_bytes']} B "
                     f"({t['sent']} / {t['delivered']} msgs); "
                     f"dropped={t['dropped']}, dead-dst purged={t['dead_dst']}, "
                     f"stale rejected={t['stale_rejected']}")
        lines.append(f"- in-flight byte high-water mark: {_mb(t['inflight_peak_bytes']):.2f} MiB")
        for h in r["handoffs"]:
            lines.append(f"  - epoch {h['epoch']}: retries={h['retries']}, "
                         f"recovered-from-checkpoint={h['recovered_from_ckpt']}, "
                         f"crashed={h['crashed']}, dropped={h['dropped_msgs']}, "
                         f"stale-rejected={h['stale_rejected']}")
        lines.append("")
    if rss_rows:
        lines.append("### OS RSS cross-check (each strategy in a fresh subprocess)")
        lines.append("| scenario | strategy | subprocess peak RSS (MiB) | ledger handoff peak (MiB) | ledger overall peak (MiB) |")
        lines.append("|---|---|---|---|---|")
        for row in rss_rows:
            lines.append(f"| {row['scenario']} | {row['strategy']} | "
                         f"{row['ru_maxrss_mib']:.2f} | "
                         f"{_mb(row['ledger_handoff_peak_bytes']):.2f} | "
                         f"{_mb(row['ledger_peak_bytes']):.2f} |")
        lines.append("")
    # Strategy comparison summary.
    pairs: Dict[str, List[dict]] = {}
    for r in reports:
        pairs.setdefault(r["scenario"], []).append(r)
    lines.append("### Strategy comparison: full-copy vs P2P")
    lines.append("| scenario | strategy | cumulative state materialized (MiB) | "
                 "handoff-window peak (MiB) | overall per-rank peak (MiB) | correct |")
    lines.append("|---|---|---|---|---|---|")
    for name, rs in pairs.items():
        for r in sorted(rs, key=lambda x: x["strategy"]):
            hw_peak = r["memory"].get("handoff_window",
                                      {}).get("max_handoff_peak_bytes", 0)
            shard_total = r["memory"].get("shard_bytes",
                                          {}).get("total_bytes", 0)
            lines.append(
                f"| {name} | {r['strategy']} | "
                f"{_mb(shard_total):.2f} | "
                f"{_mb(hw_peak):.2f} | "
                f"{_mb(r['memory']['ledger']['max_peak_bytes']):.2f} | "
                f"{overall_ok(r)} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Full experiment sweep
# --------------------------------------------------------------------------- #
def run_all(out_dir: Path = RUNS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: List[dict] = []
    rss_rows: List[dict] = []

    # 1) Baseline scale-out and scale-in under both strategies.
    for factory in (scale_out_scenario, scale_in_scenario):
        sc = factory()
        for strategy in (P2P, FULL_COPY):
            reports.append(run_scenario(sc, strategy, ckpt_root=out_dir,
                                        tag=f"{sc.name}.{strategy}"))

    # 2) Fault injection cases.
    fsc = faulty_scenario()
    specs = build_model_specs(fsc.hidden, fsc.dim)
    old_ranks = fsc.schedule[0][1]
    new_ranks = fsc.schedule[1][1]
    for fc in faulty_cases(new_ranks, old_ranks, specs):
        reports.append(run_scenario(fsc, fc.strategy, plan=fc.plan,
                                    ckpt_root=out_dir,
                                    tag=f"{fsc.name}.{fc.case}"))

    # 3) RSS cross-check on the main scale-out scenario.
    for strategy in (P2P, FULL_COPY):
        row = rss_cross_check(scale_out_scenario(), strategy)
        row["scenario"] = "scale_out_2to4"
        rss_rows.append(row)

    summary = {
        "reports": reports,
        "rss": rss_rows,
        "all_correct": all(overall_ok(r) for r in reports),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2,
                                                      sort_keys=True, default=list))
    (out_dir / "report.md").write_text(render_markdown(reports, rss_rows))
    return summary
