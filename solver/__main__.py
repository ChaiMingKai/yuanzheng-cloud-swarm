"""Unified CLI entry point for the Expedition solver.

Usage:
    python -m solver pipeline [args...]
    python -m solver continuous [args...]
    python -m solver verify <route.txt> --season 23|24|25|26 [--purchase-exp N]
    python -m solver anatomy [args...]
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(
            "Expedition Solver CLI\n\n"
            "Subcommands:\n"
            "  pipeline    Run the end-to-end map-agnostic low-OTM pipeline\n"
            "  corridors   Search from a physical gate and camp partition\n"
            "  continuous  Run the continuous portfolio search\n"
            "  verify      Strictly replay and verify a route .txt file\n"
            "  anatomy     Run structural anatomy & baseline profiling\n"
        )
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "corridors":
        from .corridors import main as sub_main
        return sub_main(rest)
    if cmd == "pipeline":
        from .pipeline import main as sub_main
        sys.argv = ["solver.pipeline", *rest]
        sub_main()
        return 0
    if cmd == "continuous":
        from .continuous import main as sub_main
        sys.argv = ["solver.continuous", *rest]
        sub_main()
        return 0
    if cmd == "anatomy":
        from .anatomy import main as sub_main
        sys.argv = ["solver.anatomy", *rest]
        sub_main()
        return 0
    if cmd == "verify":
        from rules_engine import verify_universal_route
        p = argparse.ArgumentParser(prog="python -m solver verify")
        p.add_argument("route", help="Path to route .txt file")
        p.add_argument("--season", type=int, default=24, choices=[23, 24, 25, 26])
        p.add_argument("--purchase-exp", type=int, default=0)
        from solver.core.scenario import add_options, options
        from solver.core.model import verify_solver_route
        add_options(p)
        p.add_argument("--verify-trial-loadout", action="store_true")
        ns = p.parse_args(rest)
        if ns.starting_food is not None or ns.playable_days is not None:
            verify_solver_route(ns.route, season_id=ns.season, purchase_exp=ns.purchase_exp, **options(ns))
        else:
            verify_universal_route(ns.route, season_id=ns.season, purchase_exp=ns.purchase_exp,
                                   start_grid_override=ns.start_grid_override, tower_buff_override=ns.tower_buff_override,
                                   verify_trial_loadout=ns.verify_trial_loadout, verbose=True)
        return 0
    print(f"Unknown solver subcommand: {cmd!r}. Run `python -m solver --help`.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
