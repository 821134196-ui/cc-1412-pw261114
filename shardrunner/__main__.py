"""Command-line entry: ``python -m shardrunner <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiments import (
    RUNS_DIR,
    faulty_cases,
    faulty_scenario,
    render_markdown,
    rss_cross_check,
    run_all,
    run_scenario,
    scale_in_scenario,
    scale_out_scenario,
)
from .runner import FULL_COPY, P2P
from .state import build_model_specs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sharded optimizer-state runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("all", help="run the full experiment sweep")
    sp = sub.add_parser("scenario", help="run one scenario/strategy pair")
    sp.add_argument("scenario", choices=["scale_out", "scale_in", "faulty"])
    sp.add_argument("strategy", choices=[P2P, FULL_COPY])
    sp.add_argument("--fault", choices=["wire_drop", "sender_crash",
                                        "receiver_crash", "full_copy_wire_drop"])
    sp.add_argument("--out", default=str(RUNS_DIR))
    rp = sub.add_parser("rss", help="OS RSS cross-check for one scenario")
    rp.add_argument("strategy", choices=[P2P, FULL_COPY])
    args = p.parse_args(argv)

    if args.cmd == "all":
        summary = run_all(Path(args.out) if hasattr(args, "out") else RUNS_DIR)
        print(json.dumps({"all_correct": summary["all_correct"],
                          "n_reports": len(summary["reports"]),
                          "out": str(RUNS_DIR / "report.md")}, indent=2))
        return 0 if summary["all_correct"] else 1

    if args.cmd == "rss":
        row = rss_cross_check(scale_out_scenario(), args.strategy)
        print(json.dumps(row, indent=2))
        return 0

    scen = {"scale_out": scale_out_scenario(),
            "scale_in": scale_in_scenario(),
            "faulty": faulty_scenario()}[args.scenario]
    plan = None
    tag = f"{scen.name}.{args.strategy}"
    if args.fault:
        specs = build_model_specs(scen.hidden, scen.dim)
        cases = {fc.case: fc for fc in faulty_cases(
            scen.schedule[1][1], scen.schedule[0][1], specs)}
        fc = cases[args.fault]
        plan = fc.plan
        tag = f"{scen.name}.{args.fault}"
    report = run_scenario(scen, args.strategy, plan=plan,
                          ckpt_root=Path(args.out), tag=tag)
    print(json.dumps({
        "scenario": report["scenario"],
        "strategy": report["strategy"],
        "out": report["checkpoint_dir"],
        "correctness": {k: (v.get("ok", v.get("bit_exact")) if isinstance(v, dict) else v)
                        for k, v in report["correctness"].items()},
        "peak_mib": report["memory"]["ledger"]["max_peak_bytes"] / (1024 ** 2),
    }, indent=2))
    from .experiments import overall_ok
    return 0 if overall_ok(report) else 1


if __name__ == "__main__":
    sys.exit(main())
