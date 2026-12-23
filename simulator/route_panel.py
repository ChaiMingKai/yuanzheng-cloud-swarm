"""Native route discovery, .txt/JSON replay, playback controls, and route comparison."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk

from rules_engine import Action, ActionKind, MovementFamily, RulesEngine
from rules_engine.season_adapter import (
    detect_route_weekly_plan,
    detect_s25_route_start_grid,
    load_season_expedition_data,
    parse_txt_route_actions,
    season_rule_policy,
)
from simulator.playback import (
    RoutePlayback,
    compare_route_stats_text,
    route_current_step_text,
    route_log_text,
    route_stats,
)
from simulator.result_loader import engine_for
from simulator.theme import ACCENT, BG, FG, MUTED, PANEL, STATUS_CN, WARN
from solver.core.result import (
    BEST_FOUND,
    PROVEN_STATUSES,
    ROUTE_INDEX_NAME,
    SEASON_TERMINAL_LEXICOGRAPHIC,
    ResultError,
    SolverResult,
    build_step,
    encode_action,
    route_header,
    route_index,
    route_label,
    state_digest,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ROUTES_DIR = ROOT_DIR / "routes"
SOLVER_OUTPUTS = ROOT_DIR / "solver_outputs"

_TXT_REPLAY_CACHE: dict[str, tuple[SolverResult, RulesEngine, list]] = {}
_SCORE_RE = re.compile(r"_(\d+)(?:_PureEXP)?\.txt$", re.I)


def is_txt_route(path: Path | str) -> bool:
    p = Path(path)
    return p.suffix.lower() == ".txt" and p.is_file()


def route_season(path: Path | str) -> int:
    """Infer the season from a route filename, defaulting to S24."""
    name = Path(path).name.upper()
    match = re.search(r"(?:^|[_-])S(23|24|25|26)(?:[_.-]|$)", name)
    return int(match.group(1)) if match else 24


def replay_txt_route(txt_path: Path | str, data=None) -> tuple[SolverResult, RulesEngine, list]:
    """Strictly replay a .txt route through RulesEngine and return (SolverResult, engine, states)."""
    p = Path(txt_path).resolve()
    raw_lines = p.read_text(encoding="utf-8-sig").splitlines()
    if data is None:
        season_id = route_season(p)
        req_start = detect_s25_route_start_grid(raw_lines) if season_id == 25 else None
        data = load_season_expedition_data(season_id, start_grid_override=req_start)
    else:
        season_id = int(getattr(data, "season", {}).get("season_id", 24))
        req_start = detect_s25_route_start_grid(raw_lines) if season_id == 25 else None
        cur_start = (
            getattr(data, "levels", {}).get("initial_state_day1", {}).get("team1_start_tile")
            if hasattr(data, "levels") else None
        )
        if not hasattr(data, "level_row") or (season_id == 25 and cur_start != req_start):
            data = load_season_expedition_data(season_id, start_grid_override=req_start)

    weekly_plan = detect_route_weekly_plan(raw_lines)
    opening = data.levels["initial_state_day1"]
    towers = tuple((tid, gain["buff"], gain["count"])
                   for tid, gain in sorted(data.strategic_buff_by_tile.items()))
    cache_key = (f"{season_id}:{opening['team1_start_tile']}:{opening['starting_food']['value']}:"
                 f"{towers}:{p}:{p.stat().st_mtime_ns}:{weekly_plan.policy}")
    if cache_key in _TXT_REPLAY_CACHE:
        return _TXT_REPLAY_CACHE[cache_key]

    RulesEngine.clear_movement_caches()
    policy, policy_tag = season_rule_policy(season_id)
    eng = RulesEngine(data, policy=policy, weekly_plan=weekly_plan)
    state = eng.initial_state()
    opening_food = state.food
    starting_tile = state.teams[0].tile_id
    states = [state]
    steps = []
    encoded = []
    idx = 0
    bought_exp = 0
    bagua_day = None
    accessory_tiles = frozenset(getattr(data, "accessory_tile_ids", ()))

    def _apply_buy_level(levels: int, exp_gain: int, select_team: int | None = None) -> None:
        nonlocal state, bought_exp
        prev_teams = {t.team_id for t in state.teams}
        state, events = eng.apply_purchased_exp(state, exp_gain, select_team=select_team)
        bought_exp += exp_gain
        states[-1] = state
        if steps:
            spawned = [t for t in state.teams if t.team_id not in prev_teams]
            unlocked = (spawned[0].team_id, spawned[0].tile_id) if spawned else steps[-1].team_unlocked
            buy_note = f"购买等级 +{levels} (+{exp_gain} EXP) -> Lv{state.level}"
            if spawned:
                buy_note += f"，解锁 T{spawned[0].team_id + 1} @{spawned[0].tile_id}"
            steps[-1] = replace(
                steps[-1],
                exp_after=state.exp,
                level_after=state.level,
                team_unlocked=unlocked,
                team_positions_after=tuple((t.team_id, t.tile_id) for t in state.teams),
                events=tuple([*steps[-1].events, buy_note, *events]),
                state_digest=state_digest(state),
            )

    try:
        parsed_actions = parse_txt_route_actions(raw_lines)
        for item in parsed_actions:
            cmd = item["kind"]
            tid = item["team_id"]
            if cmd == "BUY_LEVEL":
                amt = item["amount"]
                _apply_buy_level(amt // 100, amt, select_team=tid)
                continue
            k = ActionKind[cmd]
            if k is ActionKind.END_DAY:
                act = Action(k)
                res = eng.end_day(state)
            elif k is ActionKind.CLAIM_WEEKLY:
                act = Action(k, amount=item["amount"])
                res = eng.apply(state, act, amount=act.amount)
            elif k is ActionKind.PATROL:
                act = Action(k)
                res = eng.apply(state, act)
            elif k is ActionKind.SELECT_TEAM:
                act = Action(k, team_id=tid)
                res = eng.apply(state, act)
            else:
                if state.current_team_id != tid:
                    sel_act = Action(ActionKind.SELECT_TEAM, team_id=tid)
                    state = eng.apply(state, sel_act).state
                fam = MovementFamily[item["family"]] if item["family"] else None
                act = Action(k, team_id=tid, target_tile_id=item["target_tile_id"], family=fam)
                res = eng.apply(state, act, allow_gaps=(k is ActionKind.TELEPORT))
            nxt = res.state
            if bagua_day is None and eng.has_bagua(nxt):
                bagua_day = state.day
            idx += 1
            step = build_step(idx, eng, state, nxt, act, res)
            encoded.append(encode_action(act))
            steps.append(step)
            states.append(nxt)
            state = nxt
    except Exception as exc:
        raise ResultError(f"无法回放路线 {p.name}: {exc}") from exc

    pure_exp = state.exp - bought_exp
    acc_collected = tuple(sorted(set(state.occupied_tiles) & accessory_tiles))
    map_id = int(data.map.get("map_id", 28 if season_id == 24 else 27))
    scenario_desc = f"S{season_id}_MAP{map_id} ({policy_tag})"
    result = SolverResult(
        run_id=f"{pure_exp:,} Pure EXP ({state.food} Food) · {p.name}",
        horizon_days=eng.season_days,
        season_day_range=(1, eng.season_days),
        starting_food=opening_food,
        start_tile=starting_tile,
        best_rank_exp=pure_exp,
        upper_bound=0,
        search_complete=False,
        status=BEST_FOUND,
        status_reason=(
            f"Verified S{season_id} Route (Pure EXP: {pure_exp:,}, "
            f"Total EXP: {state.exp:,}, Bought EXP: {bought_exp:,}, Food Left: {state.food})"
        ),
        actions=tuple(encoded),
        steps=tuple(steps),
        policies={
            "fixed_teleport": "SCENARIO",
            "scenario": policy_tag,
            "weekly": weekly_plan.policy,
        },
        final_state_digest=state_digest(state),
        objective_kind=SEASON_TERMINAL_LEXICOGRAPHIC,
        weekly_claimed_total=state.weekly_claimed_total,
        gold_box_metric=len(state.traded_merchants),
        gold_boxes_collected=tuple(sorted(state.traded_merchants)),
        accessory_metric=len(acc_collected),
        accessory_tiles_collected=acc_collected,
    )
    result.imported_source = True
    result.imported_scenario = scenario_desc
    result.imported_report = {
        "bagua_completed_day": bagua_day,
        "pure_exp": pure_exp,
        "total_exp": state.exp,
        "purchased_exp": bought_exp,
        "final_food": state.food,
    }
    out = (result, eng, states)
    _TXT_REPLAY_CACHE[cache_key] = out
    return out


def discover_routes(season_id: int | None = 24) -> list[tuple[str, Path]]:
    """Return [(display_label, path), ...] for verified .txt and JSON routes filtered by season."""
    raw_items: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _matches_season(path: Path) -> bool:
        return season_id is None or route_season(path) == season_id

    def _score_key(path: Path) -> tuple[int, str]:
        m = _SCORE_RE.search(path.name)
        return (int(m.group(1)) if m else -1, path.name)

    for folder in (ROUTES_DIR, ROUTES_DIR / "best"):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.txt"), key=_score_key, reverse=True):
            if not _matches_season(p):
                continue
            rp = p.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            m = _SCORE_RE.search(p.name)
            sc = f"{int(m.group(1)):,}" if m else p.stem
            tier = "Lv1 零买" if "Lv1_" in p.name else ("Lv190" if "Lv190" in p.name else "")
            prefix = f"[候选 {tier}]" if tier else "[路线]"
            raw_items.append((f"{prefix} {sc} Pure EXP · {p.name}", p))

    if SOLVER_OUTPUTS.is_dir():
        index = route_index(SOLVER_OUTPUTS)
        for p in sorted(SOLVER_OUTPUTS.rglob("*.json"), reverse=True):
            if p.name == ROUTE_INDEX_NAME:
                continue
            rp = p.resolve()
            if rp in seen_paths:
                continue
            header = route_header(p)
            if not header:
                continue
            seen_paths.add(rp)
            rel = p.relative_to(SOLVER_OUTPUTS).as_posix()
            raw_items.append((route_label(p, header=header, entry=index.get(rel)), p))

    items: list[tuple[str, Path]] = []
    used: set[str] = set()
    for base_label, path in raw_items:
        label = base_label
        dup = 2
        while label in used:
            label = f"{base_label} #{dup}"
            dup += 1
        used.add(label)
        items.append((label, path))
    return items


class RoutePanelMixin:
    """Route picker, playback controls, and route comparison panel mixed into Simulator App."""

    def _replay_data(self):
        eng = getattr(self, "engine", None)
        return eng.data if eng is not None else self.data

    def _active_season_id(self) -> int:
        d = self._replay_data()
        season = getattr(d, "season", None)
        return int(season.get("season_id", 24)) if isinstance(season, dict) else 24

    def _build_route_panel(self, parent) -> None:
        files = self._route_files()
        if files and not self.route_var.get().strip():
            self.route_var.set(files[0])

        body = self._collapsible(parent, "route_files", "求解结果", top=0)
        tk.Label(body, text="路线文件（routes/ & solver_outputs/）", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
        self.route_picker = ttk.Combobox(body, textvariable=self.route_var,
                                         state="readonly", values=files)
        self.route_picker.pack(fill="x", padx=10, pady=2)
        self.route_picker.bind("<<ComboboxSelected>>", lambda _evt: self._route_load())
        tk.Button(body, text="载入结果", command=self._route_load, bg=BG, fg=FG,
                  relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(2, 6))

        self.route_summary = tk.Label(body, text="尚未载入结果", bg=PANEL, fg=FG, anchor="w",
                                      justify="left", font=("Consolas", 9), padx=10,
                                      wraplength=228)
        self.route_summary.pack(fill="x")
        self.route_status_label = tk.Label(body, text="", bg=PANEL, fg=MUTED, anchor="w",
                                           justify="left", font=("Microsoft YaHei", 9, "bold"),
                                           padx=10, wraplength=228)
        self.route_status_label.pack(fill="x", pady=(2, 6))

        body2 = self._collapsible(parent, "route_playback", "回放控制")
        row = tk.Frame(body2, bg=PANEL)
        row.pack(fill="x", padx=10)
        for txt, cmd in (("播放", self._route_play), ("暂停", self._route_pause),
                         ("重置", self._route_reset)):
            tk.Button(row, text=txt, command=cmd, bg=BG, fg=FG, relief="flat", width=6,
                      font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(
                          side="left", padx=2)
        row2 = tk.Frame(body2, bg=PANEL)
        row2.pack(fill="x", padx=10, pady=2)
        for txt, cmd in (("上一步", self._route_prev), ("下一步", self._route_next)):
            tk.Button(row2, text=txt, command=cmd, bg=BG, fg=FG, relief="flat", width=9,
                      font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(
                          side="left", padx=2)
        tk.Checkbutton(body2, text="显示完整路线", variable=self.show_full_route, bg=PANEL,
                       fg=FG, selectcolor=BG, activebackground=PANEL, activeforeground=ACCENT,
                       anchor="w", padx=14, font=("Microsoft YaHei", 9),
                       command=self._schedule_redraw).pack(fill="x", pady=(4, 0))
        self.route_progress = tk.Label(body2, text="步骤 0 / 0", bg=PANEL, fg=MUTED,
                                       anchor="w", font=("Consolas", 9), padx=10)
        self.route_progress.pack(fill="x")
        self.route_scale = tk.Scale(body2, from_=0, to=0, orient="horizontal", bg=PANEL,
                                    fg=FG, troughcolor=BG, highlightthickness=0,
                                    showvalue=False, command=self._route_seek)
        self.route_scale.pack(fill="x", padx=10)
        day_row = tk.Frame(body2, bg=PANEL)
        day_row.pack(fill="x", padx=10, pady=(2, 4))
        tk.Label(day_row, text="跳到 Day", bg=PANEL, fg=FG).pack(side="left")
        max_days = int(getattr(self.engine, "season_days", 90)) if getattr(self, "engine", None) else 90
        self.route_day_var = tk.StringVar(value="1")
        self.route_day_picker = ttk.Combobox(
            day_row, textvariable=self.route_day_var,
            values=[str(d) for d in range(1, max_days + 1)],
            width=5, state="readonly")
        self.route_day_picker.pack(side="left", padx=5)
        self.route_day_picker.bind("<<ComboboxSelected>>", lambda _evt: self._route_goto_day())

        body3 = self._collapsible(parent, "route_compare", "路线比较")
        default_a = files[0] if files else ""
        default_b = files[1] if len(files) > 1 else default_a
        self.route_compare_a_var = tk.StringVar(value=default_a)
        self.route_compare_b_var = tk.StringVar(value=default_b)
        tk.Label(body3, text="路线 A", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
        self.route_compare_a = ttk.Combobox(
            body3, textvariable=self.route_compare_a_var, state="readonly", values=files)
        self.route_compare_a.pack(fill="x", padx=10, pady=2)
        tk.Label(body3, text="路线 B", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
        self.route_compare_b = ttk.Combobox(
            body3, textvariable=self.route_compare_b_var, state="readonly", values=files)
        self.route_compare_b.pack(fill="x", padx=10, pady=2)
        tk.Button(body3, text="比较两条路线", command=self._route_compare,
                  bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9, "bold"),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(4, 2))
        self.route_compare_msg = tk.Label(
            body3, text="比较 EXP / 粮草 / 征服积分 / 占领 / 金箱 / 饰品 / 传送 / 逐日状态",
            bg=PANEL, fg=MUTED, anchor="w", justify="left", wraplength=228,
            font=("Microsoft YaHei", 8), padx=10)
        self.route_compare_msg.pack(fill="x", pady=(2, 4))

    def _route_files(self) -> list[str]:
        if getattr(self, "engine", None) is None:
            return []
        items = discover_routes(season_id=self._active_season_id())
        self._route_labels = {label: str(path) for label, path in items}
        return [label for label, _ in items]

    def _route_path(self, choice: str) -> Path:
        if not hasattr(self, "_route_labels") or choice not in getattr(self, "_route_labels", {}):
            self._route_files()
        mapped = getattr(self, "_route_labels", {}).get(choice, choice)
        p = Path(mapped)
        if p.is_absolute() and p.exists():
            return p
        if (ROOT_DIR / mapped).exists():
            return ROOT_DIR / mapped
        return SOLVER_OUTPUTS / mapped

    def _saved_run_rows(self) -> list[tuple[str, str, bool]]:
        if getattr(self, "engine", None) is None:
            return []
        rows: list[tuple[str, str, bool]] = []
        for label, path in discover_routes(season_id=self._active_season_id()):
            if is_txt_route(path):
                rows.append((label, f"验证路线 · {path.name}", False))
            else:
                try:
                    r = SolverResult.load(path)
                except ResultError as exc:
                    rows.append((label, f"无法载入：{exc}", True))
                    continue
                cn, _ = STATUS_CN.get(r.status, (r.status, MUTED))
                rows.append((label, f"{r.best_rank_exp} EXP · {cn}", r.status not in PROVEN_STATUSES))
        return rows

    def _sync_route_current_step(self) -> None:
        box = getattr(self, "route_current_step", None)
        if box is None:
            return
        if self.route is None or self.player is None:
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", "当前步骤  0 / 0\n尚未载入求解路线。")
            box.configure(state="disabled", fg=MUTED)
            return
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", route_current_step_text(self.route, self.player.index))
        box.configure(state="disabled", fg=FG)
        box.yview_moveto(0.0)

    def _prepend_route_log(self) -> None:
        if self.route is None or self.player is None:
            return
        txt = self.tabs.get("route")
        if txt is None:
            return
        txt.configure(state="normal")
        content = txt.get("1.0", "end-1c")
        marker = "\n当前步骤\n"
        pos = content.rfind(marker)
        if pos >= 0:
            txt.delete(f"1.0+{pos}c", "end")
        prefix = route_log_text(self.route, self.player.index) + "\n\n结果概览\n"
        txt.insert("1.0", prefix)
        txt.configure(state="disabled")
        txt.yview_moveto(0.0)

    def _route_load(self) -> None:
        if getattr(self, "engine", None) is None:
            return
        files = self._route_files()
        for picker in (
            getattr(self, "route_picker", None),
            getattr(self, "route_compare_a", None),
            getattr(self, "route_compare_b", None),
        ):
            if picker is not None:
                picker.configure(values=files)
        name = self.route_var.get().strip()
        if not name or name not in getattr(self, "_route_labels", {}):
            if not files:
                self.route_summary.config(text="routes/ 或 solver_outputs/ 下没有可载入路线。")
                return
            name = files[0]
            self.route_var.set(name)
        self._route_pause()
        try:
            path = self._route_path(name)
            replay_data = self._replay_data()
            if is_txt_route(path):
                result, engine, states = replay_txt_route(path, replay_data)
            else:
                result = SolverResult.load(path)
                engine = engine_for(result, replay_data)
                states = result.replay(engine)
            self.route = result
            self.route_engine = engine
            self.player = RoutePlayback(result, states)
            self._autoenable_layer("occupied")
            self.route_scale.config(to=self.player.step_count)
            if hasattr(self, "route_day_picker"):
                self.route_day_picker.configure(
                    values=[str(d) for d in range(1, engine.season_days + 1)]
                )
            self._route_refresh()
            if hasattr(self, "route_compare_b_var") and self.route_var.get().strip():
                self.route_compare_b_var.set(self.route_var.get().strip())
            if "route" in getattr(self, "tab_frames", {}):
                self.notebook.select(self.tab_frames["route"])
        except Exception as exc:
            self.route = None
            self.player = None
            self.route_summary.config(text=f"结果文件无法载入：\n{exc}")
            self.route_status_label.config(text="", fg=MUTED)
            self._schedule_redraw()

    def _route_refresh(self) -> None:
        r = self.route
        if r is None or self.player is None:
            return
        cn, colour = STATUS_CN.get(r.status, (r.status, MUTED))
        objective = "赛季终局（分级目标）" if r.is_season_objective else "本时域基准（仅经验）"
        if getattr(r, "imported_source", False):
            self.route_summary.config(
                text=(f"{r.best_rank_exp:,} Pure EXP\n"
                      f"Day {r.season_day_range[0]}–{r.season_day_range[1]}\n"
                      f"粮草 {self.player.state().food} · 八卦 Day "
                      f"{r.imported_report.get('bagua_completed_day', '?')}\n"
                      "完整引擎回放通过"))
            self.route_status_label.config(text="验证路线 · 引擎全步回放通过", fg=ACCENT)
        else:
            self.route_summary.config(
                text=(f"{r.run_id}\n"
                      f"目标 {objective}\n"
                      f"第 {r.season_day_range[0]}–{r.season_day_range[1]} 天  起始粮草 {r.starting_food}\n"
                      f"最佳 {r.best_rank_exp} 经验\n"
                      f"上界 {r.upper_bound}\n"
                      f"差距 {r.gap}\n"
                      f"金箱子 {r.gold_box_metric}  饰品地块 {r.accessory_metric}\n"
                      f"周任务已领 {r.weekly_claimed_total}"))
            self.route_status_label.config(text=f"{cn}  [{r.status}]", fg=colour)
        self.route_progress.config(text=self.player.progress_text())
        step = self.player.current_step()
        if step is not None:
            self.route_day_var.set(str(step.day))
        if int(self.route_scale.get()) != self.player.index:
            self.route_scale.set(self.player.index)
        self._fill_route_tab()
        self._schedule_redraw()

    def _route_compare(self) -> None:
        name_a = self.route_compare_a_var.get().strip()
        name_b = self.route_compare_b_var.get().strip()
        if not name_a or not name_b:
            self.route_compare_msg.config(text="请选择路线 A 和路线 B。", fg=WARN)
            return
        try:
            pa = self._route_path(name_a)
            pb = self._route_path(name_b)
            replay_data = self._replay_data()
            ra = replay_txt_route(pa, replay_data)[0] if is_txt_route(pa) else SolverResult.load(pa)
            rb = replay_txt_route(pb, replay_data)[0] if is_txt_route(pb) else SolverResult.load(pb)
            text = compare_route_stats_text(name_a, route_stats(ra), name_b, route_stats(rb))
        except Exception as exc:
            self.route_compare_msg.config(text=f"无法比较：{exc}", fg=WARN)
            return
        self._write_tab("compare", (text + "\n", None))
        self.route_compare_msg.config(text="已按当前规则 replay 验证后比较。", fg=MUTED)
        self.notebook.select(self.tab_frames["compare"])

    def _route_goto(self, index: int) -> None:
        if self.player is None:
            return
        self.player.goto(index)
        self._route_refresh()

    def _route_seek(self, value) -> None:
        if self.player is None:
            return
        before = self.player.index
        if self.player.seek(value) != before:
            self._route_refresh()

    def _route_goto_day(self) -> None:
        if self.route is None or self.player is None:
            return
        try:
            wanted = int(self.route_day_var.get())
        except ValueError:
            return
        for step in self.route.steps:
            if step.day >= wanted:
                self._route_pause()
                self._route_goto(0 if wanted <= 1 else step.index)
                return
        self._route_goto(self.player.step_count)

    def _route_next(self) -> None:
        self._route_goto((self.player.index + 1) if self.player else 0)

    def _route_prev(self) -> None:
        self._route_goto((self.player.index - 1) if self.player else 0)

    def _route_reset(self) -> None:
        self._route_pause()
        self._route_goto(0)

    def _route_play(self) -> None:
        if self.player is None or self.player.playing:
            return
        self.player.play()
        self._route_refresh()
        self._route_tick()

    def _route_pause(self) -> None:
        if self.player is not None:
            self.player.pause()
        if self._play_job is not None:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None

    def _route_tick(self) -> None:
        if self.player is None or not self.player.playing:
            return
        if not self.player.tick():
            self._route_refresh()
            return
        self._route_refresh()
        if self.player.playing:
            self._play_job = self.after(650, self._route_tick)
