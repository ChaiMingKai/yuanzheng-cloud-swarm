"""Expedition multi-season interactive simulator and route viewer.

Presentation layer only: all game rules, costs, and transitions are delegated
to `rules_engine`.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from pathlib import Path

from rules_engine import RulesEngine, load_data
from rules_engine.geometry import lattice_from_registration
from simulator.basemap import BaseMap
from simulator.canvas import CanvasMixin
from simulator.inspector_tabs import InspectorTabsMixin
from simulator.manual import ManualSession
from simulator.manual_panel import ManualPanelMixin
from simulator.playback import RoutePlayback
from simulator.route_panel import RoutePanelMixin, SOLVER_OUTPUTS
from solver.core.result import SolverResult
from simulator.settings import UISettings
from simulator.theme import (
    ACCENT, BG, Collapsible, DEFAULT_LAYERS, FG, LAYERS,
    LEFT_INNER_WIDTH, LEFT_PANEL_WIDTH, MIN_MAP_WIDTH, MUTED,
    PANEL, RAIL_WIDTH, RIGHT_PANEL_WIDTH, SELF_SCROLLING_CLASSES,
    TYPE_STYLE, WARN,
)

ROOT = Path(__file__).resolve().parent.parent


class App(CanvasMixin, RoutePanelMixin, ManualPanelMixin, InspectorTabsMixin, tk.Tk):
    def __init__(self, settings_path=None, *, data_override=None,
                 basemap_factory=None) -> None:
        super().__init__()
        #: window preferences only -- never game state. See `simulator.settings`.
        self.settings = UISettings(settings_path)
        self.title("S24 忍界远征 · 模拟器与数据浏览器")
        self.geometry("1680x980")
        self.configure(bg=BG)
        self.minsize(1024, 640)

        splash = tk.Label(self, text="载入基准数据 ...", bg=BG, fg=FG, font=("Microsoft YaHei", 14))
        splash.pack(expand=True)
        self.update()

        self.data = data_override if data_override is not None else load_data()
        # Alternate-season map browsing must not instantiate or invoke an
        # S24-specific settlement engine on a different season's terrain.
        self.engine = RulesEngine(self.data) if data_override is None else None
        self.lat = lattice_from_registration(self.data.map["image_registration"])

        def progress(msg, frac):
            splash.config(text=f"{msg}  ({frac * 100:.0f}%)")
            self.update()

        self.basemap = basemap_factory(progress) if basemap_factory else BaseMap(progress)
        splash.destroy()

        self.scale = 0.16
        self.cx = self.basemap.width / 2
        self.cy = self.basemap.height / 2
        self.selected: int | None = None
        self.highlight: set[int] = set()
        self.highlight_label = ""
        self.search_hits: set[int] = set()
        self.mode = tk.StringVar(value="浏览")
        # v23: the overlays the window opens with are the USER's, if they have
        # ever saved a set. `UISettings.layers` returns one entry per layer this
        # build has, taking the saved value where there is one and the built-in
        # recommendation where there is not -- so adding a layer in a future
        # version cannot reset the ones they already chose.
        #
        # Read ONCE, here. It is a starting position, not a policy the app keeps
        # reasserting: everything the user toggles afterwards stands for the rest
        # of the session, and a mode switch never reapplies this.
        opening = self.settings.layers([k for k, _ in LAYERS], DEFAULT_LAYERS)
        self.layer_vars = {k: tk.BooleanVar(value=opening[k]) for k, _ in LAYERS}
        #: the twelve 饰品地块, from the canonical layer. Never re-derived here:
        #: 1418 tiles pay a 饰品补给券 and none of that makes them accessory tiles.
        self.accessory_tiles = frozenset(self.data.accessory_tile_ids)
        self.sim_state = None
        # --- manual validation session. Headless object; this file only shows
        # what it computes and asks it to execute. No transition happens here.
        self.session: ManualSession | None = None
        self.pending_offers: list = []
        self.manual_file_var = tk.StringVar()
        # --- solver result playback. The states are REPLAYED from the saved
        # action trace through `self.engine`; the artifact's own per-step rows
        # are shown only as text, never trusted for the map.
        self.route: SolverResult | None = None
        self.route_engine: RulesEngine | None = None
        #: navigation state lives in a headless object so it can be tested
        #: without a window, and so the GUI cannot acquire a rule by accident
        self.player: RoutePlayback | None = None
        self.route_var = tk.StringVar(value="")
        self._play_job = None
        self.show_full_route = tk.BooleanVar(value=False)
        self._photo = None
        self._drag = None
        self._pending = None
        # ---- v20 UI state.  Session-lived, never persisted: the simulator has
        # no settings file and a fold state does not justify inventing one.
        self.left_collapsed = False
        self.right_collapsed = False
        self.sections: dict[str, Collapsible] = {}
        #: right-hand tab to restore when the right panel is re-opened
        self._right_tab_key = "tile"
        self._last_mode = self.mode.get()
        self._auto_collapsing = False

        self._build_ui()
        self.bind("<Configure>", self._on_configure)
        self.after(60, self._fit)

    def _on_configure(self, _event=None) -> None:
        self._auto_collapse_for_width()
        self._schedule_redraw()

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(10, 5))
        style.map("TNotebook.Tab", background=[("selected", BG)])

        outer = tk.Frame(self, bg=BG)
        self.outer = outer
        outer.pack(fill="both", expand=True)

        # ---- left: the full control column, and the rail it folds into ----
        left_host = tk.Frame(outer, bg=PANEL, width=LEFT_PANEL_WIDTH)
        left_host.pack_propagate(False)
        self.left_host = left_host
        head = tk.Frame(left_host, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text="控制台", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8), padx=8).pack(side="left")
        tk.Button(head, text="◀", command=self._toggle_left, bg=BG, fg=ACCENT,
                  relief="flat", width=3, font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(side="right", padx=4, pady=3)
        body = tk.Frame(left_host, bg=PANEL)
        body.pack(fill="both", expand=True)
        lc = tk.Canvas(body, bg=PANEL, highlightthickness=0, width=LEFT_INNER_WIDTH)
        sb = tk.Scrollbar(body, orient="vertical", command=lc.yview)
        lc.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        lc.pack(side="left", fill="both", expand=True)
        left = tk.Frame(lc, bg=PANEL, width=LEFT_INNER_WIDTH)
        win = lc.create_window((0, 0), window=left, anchor="nw", width=LEFT_INNER_WIDTH)
        left.bind("<Configure>", lambda e: lc.configure(scrollregion=lc.bbox("all")))
        lc.bind("<Configure>", lambda e: lc.itemconfigure(win, width=e.width))
        self._left_canvas = lc
        self._left_inner = left
        self._build_left(left)

        self.left_rail = tk.Frame(outer, bg=PANEL, width=RAIL_WIDTH)
        self.left_rail.pack_propagate(False)
        self._build_left_rail(self.left_rail)

        # ---- right: the notebook, and the strip it folds into ----
        right = tk.Frame(outer, bg=PANEL, width=RIGHT_PANEL_WIDTH)
        right.pack_propagate(False)
        self.right_host = right
        self._build_right(right)

        self.right_rail = tk.Frame(outer, bg=PANEL, width=RAIL_WIDTH)
        self.right_rail.pack_propagate(False)
        self._build_right_rail(self.right_rail)

        centre = tk.Frame(outer, bg=BG)
        self.centre = centre
        self.canvas = tk.Canvas(centre, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.Label(centre, text="", bg=PANEL, fg=MUTED, anchor="w",
                               font=("Consolas", 9), padx=8, pady=3)
        self.status.pack(fill="x", side="bottom")

        self._apply_layout()

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Motion>", self._on_hover)
        self.bind("<plus>", lambda e: self._zoom(1.25))
        self.bind("<minus>", lambda e: self._zoom(0.8))
        self.bind("<Key-f>", lambda e: self._fit())
        self.bind("<Key-bracketleft>", lambda e: self._toggle_left())
        self.bind("<Key-bracketright>", lambda e: self._toggle_right())
        # One router on the `all` bindtag, which fires LAST -- after any widget
        # or class binding. Anything that handled the wheel itself and returned
        # "break" never reaches it; anything that handled it WITHOUT breaking
        # (Text, Listbox) is skipped by class. See `_wheel_router`.
        self.bind_all("<MouseWheel>", self._wheel_router, add="+")
        # X11 delivers the wheel as buttons 4/5 instead of <MouseWheel>.
        self.bind_all("<Button-4>", self._wheel_router, add="+")
        self.bind_all("<Button-5>", self._wheel_router, add="+")

    @staticmethod
    def _wheel_steps(event) -> int:
        """Scroll units for one wheel event, on every platform Tk reports.

        Windows and macOS send `<MouseWheel>` with a `delta`; X11 sends
        `<Button-4>` / `<Button-5>` with no useful delta. Windows deltas arrive
        in multiples of 120 (a "notch"); macOS sends small values and must not be
        divided or a normal flick would scroll nothing.
        """
        num = getattr(event, "num", None)
        if num == 4:
            return -1
        if num == 5:
            return 1
        delta = getattr(event, "delta", 0) or 0
        if delta == 0:
            return 0
        if abs(delta) >= 120:                       # Windows notches
            return -int(delta / 120)
        return -1 if delta > 0 else 1               # macOS fine-grained

    @staticmethod
    def _is_inside(widget, ancestor) -> bool:
        """Tk widget-path containment. `.a.b` is inside `.a`, `.ab` is not."""
        if widget is None or ancestor is None:
            return False
        path, root = str(widget), str(ancestor)
        return path == root or path.startswith(root + ".")

    def _wheel_target(self, event):
        """The widget the pointer is actually over.

        `winfo_containing` is the authority rather than `event.widget`: which
        widget a wheel event is *delivered* to has differed across Tk versions
        and platforms (older Windows Tk sent it to the focused widget), while the
        pointer position is unambiguous everywhere.
        """
        try:
            return self.winfo_containing(event.x_root, event.y_root) or event.widget
        except (KeyError, tk.TclError):              # pragma: no cover
            return event.widget

    def _wheel_router(self, event):
        """Send the wheel wherever the cursor is, and nowhere else.

        The rules, in order:

        * a **self-scrolling child** (the preview box, the status box, the action
          list, a combobox) keeps its own wheel -- it is the thing the user is
          pointing at;
        * anything else **inside the left column** scrolls the left column, which
          is the whole point: ordinary Labels, Buttons, Frames, Entries,
          Radiobuttons, Checkbuttons and the empty background all route here
          rather than swallowing the event;
        * anything else -- the map, the right notebook -- is left alone, so map
          zoom and right-hand scrolling are untouched. This router never zooms
          and never scrolls the right panel.

        Returns "break" only when it actually consumed the event.
        """
        if self.left_collapsed:
            # nothing to scroll: the column is a 44px rail of buttons, and
            # routing here would be invisible behaviour with no visible effect
            return None
        target = self._wheel_target(event)
        if target is None:
            return None
        try:
            if target.winfo_class() in SELF_SCROLLING_CLASSES:
                return None
        except tk.TclError:                          # pragma: no cover
            return None
        if not self._is_inside(target, self.left_host):
            return None
        steps = self._wheel_steps(event)
        if steps:
            self._left_canvas.yview_scroll(steps, "units")
        return "break"

    def _refresh_left_scrollregion(self) -> None:
        """Re-measure the left column and keep the view inside it.

        Called after anything that changes the column's height -- a section
        folding, a mode switch, a manual refresh that rebuilt the weekly or
        patrol buttons. Without it the scrollregion keeps yesterday's height and
        the thumb either cannot reach the bottom or floats past the end.

        The current position is preserved where it still exists and clamped
        where it does not, so folding a tall section does not leave the user
        looking at blank space below the content.
        """
        canvas = getattr(self, "_left_canvas", None)
        if canvas is None:
            return
        canvas.update_idletasks()
        box = canvas.bbox("all")
        if box is None:
            return
        canvas.configure(scrollregion=box)
        first, last = canvas.yview()
        if last >= 1.0 and first > 0.0:
            content = max(1, box[3] - box[1])
            visible = canvas.winfo_height()
            canvas.yview_moveto(max(0.0, (content - visible) / content))

    def _apply_layout(self) -> None:
        """Repack the five columns for the current fold state.

        A folded panel is `pack_forget`-ed, so its width goes back to the canvas
        instead of staying behind as an empty column.  Nothing else is touched:
        `self.scale`, `self.cx`, `self.cy`, `self.selected`, the session and the
        notebook selection are all instance state that this method never reads.
        The redraw that follows re-renders the same world centre at the same
        zoom into a wider viewport, which is why collapsing does not lose the
        user's place on a route.
        """
        for widget in (self.left_host, self.left_rail, self.right_host,
                       self.right_rail, self.centre):
            widget.pack_forget()
        (self.left_rail if self.left_collapsed else self.left_host).pack(
            side="left", fill="y")
        (self.right_rail if self.right_collapsed else self.right_host).pack(
            side="right", fill="y")
        # packed last so it takes whatever the two sides left behind
        self.centre.pack(side="left", fill="both", expand=True)
        self._refresh_rails()
        # re-expanding restores a working scroller immediately: no restart, and
        # no stale scrollregion measured while the column was unmapped
        if not self.left_collapsed:
            self._refresh_left_scrollregion()
        self._schedule_redraw()

    def _toggle_left(self) -> None:
        self.left_collapsed = not self.left_collapsed
        self._apply_layout()

    def _toggle_right(self) -> None:
        """Fold the right column, remembering which tab to come back to."""
        if not self.right_collapsed:
            self._right_tab_key = self._current_tab_key()
        self.right_collapsed = not self.right_collapsed
        self._apply_layout()
        if not self.right_collapsed:
            frame = self.tab_frames.get(self._right_tab_key)
            if frame is not None:
                self.notebook.select(frame)

    def _current_tab_key(self) -> str:
        try:
            current = self.notebook.select()
        except tk.TclError:                                   # pragma: no cover
            return self._right_tab_key
        for key, frame in self.tab_frames.items():
            if str(frame) == str(current):
                return key
        return self._right_tab_key

    def _build_left_rail(self, parent) -> None:
        """The compact column left behind when 控制台 is folded.

        Six controls and a team badge -- expand, undo, redo, focus, end day,
        save.  Deliberately NOT the layer checkboxes: a folded panel that still
        showed nineteen toggles would not have been folded.
        """
        self.rail_buttons: dict = {}
        self.rail_buttons["expand"] = tk.Button(
            parent, text="▶", command=self._toggle_left, bg=BG, fg=ACCENT,
            relief="flat", font=("Microsoft YaHei", 9), activebackground=ACCENT)
        self.rail_buttons["expand"].pack(fill="x", padx=3, pady=(4, 8))
        for key, text, cmd, tip in (
                ("undo", "撤", self._manual_undo, "撤销上一步"),
                ("redo", "重", self._manual_redo, "重做"),
                ("focus", "定", self._manual_focus_team, "定位到当前队伍"),
                ("end_day", "日", self._manual_end_day, "结束当天 -> 次日 05:00"),
                ("save", "存", self._manual_save, "保存本次手动运行")):
            self.rail_buttons[key] = self._rail_button(parent, text, cmd, tip)
        self.rail_team = tk.Label(parent, text="", bg=PANEL, fg=MUTED, anchor="n",
                                  justify="center", font=("Consolas", 8), wraplength=38)
        self.rail_team.pack(fill="x", pady=(10, 0))

    def _build_right_rail(self, parent) -> None:
        """The strip left behind when the info column is folded.

        Expand, the selected grid, and how many actions the engine currently
        offers on it.  No log and no state table -- those are what folding it
        was for.
        """
        self.right_rail_expand = tk.Button(
            parent, text="◀", command=self._toggle_right, bg=BG, fg=ACCENT,
            relief="flat", font=("Microsoft YaHei", 9), activebackground=ACCENT)
        self.right_rail_expand.pack(fill="x", padx=3, pady=(4, 8))
        self.rail_selected = tk.Label(parent, text="", bg=PANEL, fg=FG, anchor="n",
                                      justify="center", font=("Consolas", 8), wraplength=38)
        self.rail_selected.pack(fill="x")

    def _rail_button(self, parent, text: str, cmd, tip: str):
        btn = tk.Button(parent, text=text, command=cmd, bg=BG, fg=FG, relief="flat",
                        font=("Microsoft YaHei", 9), activebackground=ACCENT)
        btn.pack(fill="x", padx=3, pady=2)
        # Tk has no tooltip; the status bar is already there and already read
        btn.bind("<Enter>", lambda e, t=tip: self.status.config(text=t))
        return btn

    def _refresh_rails(self) -> None:
        """Keep the two compact strips truthful.  Reads state, never writes it."""
        if not hasattr(self, "rail_team"):
            return
        if self.session is not None:
            st = self.session.state
            self.rail_team.config(
                text=f"T{st.current_team_id + 1}\nD{st.day}\n旗{st.daily_patrol_flags}"
                     f"\n积分\n{st.conquest_points}")
        else:
            self.rail_team.config(text="")
        if self.selected:
            count = len(self.pending_offers) if self.session is not None else 0
            self.rail_selected.config(
                text=f"{self.selected}" + (f"\n{count}项" if self.session else ""))
        else:
            self.rail_selected.config(text="")

    def _auto_collapse_for_width(self) -> None:
        """On a narrow window, fold a sidebar rather than squeeze the map.

        One-directional on purpose: it folds, it never unfolds.  Re-opening a
        panel the user closed the moment the window grows would be the UI
        arguing with them.
        """
        if self._auto_collapsing:
            return
        width = self.winfo_width()
        if width <= 1:
            return
        used = (RAIL_WIDTH if self.left_collapsed else LEFT_PANEL_WIDTH)
        used += (RAIL_WIDTH if self.right_collapsed else RIGHT_PANEL_WIDTH)
        if width - used >= MIN_MAP_WIDTH:
            return
        self._auto_collapsing = True
        try:
            if not self.right_collapsed:
                self._toggle_right()
            elif not self.left_collapsed:
                self._toggle_left()
        finally:
            self._auto_collapsing = False

    def _collapsible(self, parent, key: str, title: str, *, expanded: bool = True,
                     top: int = 14):
        """Register one foldable section and hand back its body frame."""
        section = Collapsible(parent, key, title, expanded=expanded, top=top,
                              on_toggle=self._on_section_toggle)
        self.sections[key] = section
        return section.body

    def _on_section_toggle(self) -> None:
        self._refresh_left_scrollregion()

    def _layer_preset(self, keys) -> None:
        """Switch the overlay set.  Presentation only; no tile is reclassified."""
        for key, var in self.layer_vars.items():
            var.set(key in keys)
        self._schedule_redraw()

    def _autoenable_layer(self, key: str) -> None:
        """Switch a layer on for convenience -- unless the user has spoken.

        Starting or loading a run turns 已占领 (and the legal-target overlay) on,
        which is helpful right up until someone has deliberately saved "only
        已占领" as their default and the app keeps re-enabling something else.
        A saved preference outranks a convenience.
        """
        if not self.settings.has_layer_preference():
            self.layer_vars[key].set(True)
            self._schedule_redraw()

    def _layer_visibility(self) -> dict:
        """What is on screen right now, by stable layer id."""
        return {key: bool(var.get()) for key, var in self.layer_vars.items()}

    def _layers_save_default(self) -> None:
        """保存当前图层为默认 -- the only thing that writes the preference.

        Whatever is ticked now becomes what the window opens with next launch.
        "Only 已占领" is a perfectly good answer and is stored exactly as such.
        """
        try:
            path = self.settings.save_layers(self._layer_visibility())
        except OSError as exc:                                # pragma: no cover
            self.layer_msg.config(text=f"保存失败：{exc}", fg=WARN)
            return
        on = [label for key, label in LAYERS if self.layer_vars[key].get()]
        self.layer_msg.config(
            text=f"已保存为默认（{len(on)} 项）：{'、'.join(on) or '全部关闭'}\n{path}",
            fg=FG)

    def _layers_restore_recommended(self) -> None:
        """恢复系统推荐 -- changes the VIEW, never the saved preference.

        Deliberately not a "reset": someone who wants to look at the built-in set
        for a moment has not asked to throw away the one they saved. It stays on
        disk until they press 保存当前图层为默认 again.
        """
        self._layer_preset(DEFAULT_LAYERS)
        self._refresh_layer_msg(
            prefix="已切换到系统推荐（未改动已保存的默认，如需覆盖请再点保存）")

    def _refresh_layer_msg(self, prefix: str = "") -> None:
        if not hasattr(self, "layer_msg"):
            return
        if self.settings.has_layer_preference():
            state = "启动时使用你保存的图层默认"
        else:
            state = "尚未保存个人默认，启动时使用系统推荐"
        self.layer_msg.config(text=(prefix + "\n" if prefix else "") + state, fg=MUTED)

    def _build_left(self, parent) -> None:
        """The control column, in independently foldable sections.

        What is expanded by default is what someone walking a route touches on
        every step; 图层, 搜索 and 验证检查点 start folded because none of them is
        needed to click a tile, read the legal actions and execute one, and the
        checkpoint form alone is nine entry boxes tall.
        """
        body = self._collapsible(parent, "mode", "模式", top=12)
        for m in ("浏览", "手动模拟", "求解路线", "验证记录"):
            tk.Radiobutton(body, text=m, variable=self.mode, value=m, bg=PANEL, fg=FG,
                           selectcolor=BG, activebackground=PANEL, activeforeground=ACCENT,
                           anchor="w", padx=14, font=("Microsoft YaHei", 9),
                           command=self._on_mode).pack(fill="x")

        body = self._collapsible(parent, "layers", "图层", expanded=False)
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x", padx=10, pady=(0, 2))
        for txt, keys in (("全选", tuple(k for k, _ in LAYERS)), ("全不选", ())):
            tk.Button(row, text=txt, command=lambda k=keys: self._layer_preset(k),
                      bg=BG, fg=FG, relief="flat", width=7,
                      font=("Microsoft YaHei", 9),
                      activebackground=ACCENT).pack(side="left", padx=2)
        tk.Button(body, text="保存当前图层为默认", command=self._layers_save_default,
                  bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(2, 1))
        tk.Button(body, text="恢复系统推荐", command=self._layers_restore_recommended,
                  bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=1)
        self.layer_msg = tk.Label(body, text="", bg=PANEL, fg=MUTED, anchor="w",
                                  justify="left", wraplength=228,
                                  font=("Microsoft YaHei", 8), padx=10)
        self.layer_msg.pack(fill="x", pady=(0, 2))
        self._refresh_layer_msg()
        for key, label in LAYERS:
            tk.Checkbutton(body, text=label, variable=self.layer_vars[key], bg=PANEL, fg=FG,
                           selectcolor=BG, activebackground=PANEL, activeforeground=ACCENT,
                           anchor="w", padx=14, font=("Microsoft YaHei", 9),
                           command=self._schedule_redraw).pack(fill="x")

        body = self._collapsible(parent, "search", "搜索", expanded=False)
        self.search_var = tk.StringVar()
        entry = tk.Entry(body, textvariable=self.search_var, bg=BG, fg=FG,
                         insertbackground=FG, relief="flat")
        entry.pack(fill="x", padx=10, pady=2)
        entry.bind("<Return>", lambda ev: self._do_search())
        tk.Label(body,
                 text="地块ID · 行,列 · 等级N · 首领 · 瞭望塔\n营地 · 传送点 · 徽章 · 试炼场 · 商人\n石板 · 历练 · 屏障 · 普通战斗",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei", 7), anchor="w",
                 justify="left", padx=10).pack(fill="x")
        tk.Button(body, text="搜索", command=self._do_search, bg=BG, fg=FG, relief="flat",
                  font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(fill="x", padx=10, pady=4)
        self.search_info = tk.Label(body, text="", bg=PANEL, fg=MUTED, anchor="w",
                                    font=("Consolas", 8), padx=10, justify="left")
        self.search_info.pack(fill="x")

        body = self._collapsible(parent, "view", "视图")
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x", padx=10)
        for txt, cmd in (("－", lambda: self._zoom(0.8)), ("＋", lambda: self._zoom(1.25)),
                         ("全图", self._fit)):
            tk.Button(row, text=txt, command=cmd, bg=BG, fg=FG, relief="flat", width=5,
                      font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(side="left", padx=2)
        tk.Button(body, text="清除高亮", command=self._clear_highlight, bg=BG, fg=FG,
                  relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(8, 2))

        self.sim_frame = tk.Frame(parent, bg=PANEL)
        self._build_sim_panel(self.sim_frame)
        self.route_frame = tk.Frame(parent, bg=PANEL)
        self._build_route_panel(self.route_frame)
        self.validation_frame = tk.Frame(parent, bg=PANEL)
        self._build_validation_panel(self.validation_frame)
        self._on_mode()

    def _on_mode(self):
        """Three separate modes, and no shared mutable state between them.

        手动模拟 owns a `ManualSession`; 求解路线 owns a `RoutePlayback` over a
        stored artifact; 验证记录 only loads. Manual editing and solver replay
        never write to the same object, so a hand-played route can never be
        mistaken for -- or overwrite -- a search result.
        """
        mode = self.mode.get()
        for name, frame in (("手动模拟", self.sim_frame),
                            ("求解路线", self.route_frame),
                            ("验证记录", self.validation_frame)):
            if mode == name:
                frame.pack(fill="x", pady=(14, 0))
            else:
                frame.pack_forget()
        if mode != "求解路线":
            self._route_pause()
        # v20: only on a REAL mode change. `_on_mode` is also called after a
        # load and during setup, and re-selecting the tab every time would keep
        # yanking a user who had deliberately opened 地块 back to 手动.
        if mode != self._last_mode:
            if mode == "手动模拟":
                self.notebook.select(self.tab_frames["manual"])
            elif mode == "验证记录":
                self.notebook.select(self.tab_frames["validation"])
            elif mode == "求解路线" and "route" in getattr(self, "tab_frames", {}):
                self.notebook.select(self.tab_frames["route"])
        self._last_mode = mode
        self._refresh_rails()
        self._refresh_left_scrollregion()
        self._schedule_redraw()
        if mode == "求解路线" and getattr(self, "engine", None) is not None:
            if self.route is None or self.player is None:
                self._route_load()

    @property
    def display_state(self):
        """The state the map draws: the replayed one in 求解路线, else the sim.

        The route state is the one the ENGINE produced from the saved action
        trace, never a snapshot the artifact asserted, so the map cannot show a
        world the rules would not agree with.
        """
        if self.mode.get() == "求解路线" and self.player is not None:
            return self.player.state()
        if self.session is not None:
            return self.session.state
        return self.sim_state

    def current_route_step(self):
        return self.player.current_step() if self.player is not None else None


def main() -> int:
    App().mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
