"""Launch the S23–S26 Expedition simulator."""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator.app import App  # noqa: E402
from simulator.route_panel import is_txt_route  # noqa: E402
from simulator.season_integrated import SameSimulatorArchiveApp  # noqa: E402
from simulator.windowing import maximize_window  # noqa: E402

AVAILABLE_SEASONS = (23, 24, 25, 26)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Expedition S23/S24/S25/S26 Simulator")
    parser.add_argument(
        "--season", type=int, choices=AVAILABLE_SEASONS, default=24,
        help="Season to open",
    )
    parser.add_argument(
        "--route", nargs="?", const="best", default=None,
        help="Open best route (or explicit path/substring) in the native route replay tab",
    )
    parser.add_argument(
        "--route-day", type=int, default=1,
        help="Jump replay to the start of this day (1-90 for S23/S24/S26, 1-97 for S25)",
    )
    args = parser.parse_args(argv)
    season = args.season
    max_day = 97 if season == 25 else 90
    if not 1 <= args.route_day <= max_day:
        parser.error(f"--route-day must be between 1 and {max_day}")

    while True:
        app = App() if season == 24 else SameSimulatorArchiveApp(season)
        maximize_window(app)
        if args.route is not None:
            route_arg = args.route
            route_path = None if route_arg.lower() == "best" else Path(route_arg).expanduser().resolve()

            def open_native():
                app.mode.set("求解路线")
                app._on_mode()
                app.notebook.select(app.tab_frames["route"])
                files = app._route_files()
                if not files:
                    app.route_summary.config(text="无法在求解路线列表找到可回放路线文件")
                    return
                chosen = files[0]
                if route_arg.lower() != "best":
                    for label in files:
                        p = app._route_path(label)
                        if (route_path is not None and p.resolve() == route_path) or (
                            route_arg in label or route_arg in p.name
                        ):
                            chosen = label
                            break
                    else:
                        if route_path is not None and is_txt_route(route_path):
                            app._route_labels[route_path.name] = str(route_path)
                            chosen = route_path.name
                app.route_var.set(chosen)
                app._route_load()
                if app.player is not None and args.route_day > 1:
                    app.route_day_var.set(str(args.route_day))
                    app._route_goto_day()

            app.after(50, open_native)

        next_season = [season]
        destroyed = [False]

        def mark_destroyed(event):
            if event.widget is app:
                destroyed[0] = True

        app.bind("<Destroy>", mark_destroyed, add="+")

        menu_bar = tk.Menu(app)
        season_menu = tk.Menu(menu_bar, tearoff=False)
        for target in AVAILABLE_SEASONS:
            title = f"S{target} / Map{target + 4}"
            if target == 24:
                title += " · 完整模拟器"
            elif target == 25:
                title += " · 赛季模拟器 (97天)"
            else:
                title += " · 赛季模拟器 (90天)"

            def switch_to(t=target):
                if t == season:
                    return
                next_season[0] = t
                if not destroyed[0]:
                    app.destroy()

            season_menu.add_command(label=title, command=switch_to)
        menu_bar.add_cascade(label="赛季切换 (" + " / ".join(f"S{s}" for s in AVAILABLE_SEASONS) + ")", menu=season_menu)
        app.config(menu=menu_bar)
        app.mainloop()
        if next_season[0] == season:
            return 0
        season = next_season[0]


if __name__ == "__main__":
    raise SystemExit(main())
