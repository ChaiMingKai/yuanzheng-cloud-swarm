"""Manual simulation sidebar, action execution, checkpoint validation, and log panel."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk

from rules_engine import Action, ActionKind
from rules_engine.engine import RuleNotResolved
from simulator.manual import (
    EXP_SOURCE_CN, MANUAL_RUNS, ManualError, ManualSession,
    patrol_offers, team_offers, tile_offers, weekly_offers,
)
from simulator.theme import (
    ACCENT, BG, FG, MUTED, PANEL, PREVIEW_LINES, STATUS_LINES, WARN,
)


class ManualPanelMixin:
    """Manual simulation controls and validation tabs mixed into Simulator App."""

    def _build_sim_panel(self, parent) -> None:
        """手动模拟 / MANUAL SIMULATION.

        A person plays a real route here -- a video, their own account, anything
        -- and every click asks `ManualSession` for a transition through the
        production `RulesEngine`.  There is no arithmetic in this file: if the
        panel could compute a Food cost itself, reproducing an uploader's score
        would prove nothing about the rule model.

        It is also not a solver.  Nothing here picks a target, a weekly amount
        or a Flying use; a human route may be strong at Day 7 and poor at Day
        90, and reproducing it exactly -- mistakes included -- is the point.
        """
        body = self._collapsible(parent, "manual_run", "手动模拟", top=0)
        tk.Label(body, text="起始粮草（账号差异；0购买理论口径 6800）", bg=PANEL, fg=MUTED,
                 anchor="w", justify="left", wraplength=228,
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
        self.food_var = tk.StringVar(value="6800")
        tk.Entry(body, textvariable=self.food_var, bg=BG, fg=FG, insertbackground=FG,
                 relief="flat").pack(fill="x", padx=10, pady=2)
        tk.Button(body, text="开始新的手动运行（Day1）", command=self._manual_start,
                  bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(2, 6))

        # Deliberately OUTSIDE every section: the status block is the running
        # answer to "where am I", and folding a section must never hide it.
        #
        # v21: a FIXED-HEIGHT scrolling Text, not a growing Label. It sits above
        # the action list, so every line it gained used to push 执行选中动作 down
        # the screen -- and its text length varies with whatever just happened
        # (an end-of-day summary is many times longer than "已撤销").
        host = tk.Frame(parent, bg=PANEL)
        host.pack(fill="x", padx=10, pady=(2, 4))
        self.manual_status = tk.Text(host, height=STATUS_LINES, bg=BG, fg=FG,
                                     wrap="word", relief="flat", font=("Consolas", 9),
                                     padx=6, pady=4, highlightthickness=0)
        sb = tk.Scrollbar(host, command=self.manual_status.yview, width=10)
        self.manual_status.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.manual_status.pack(side="left", fill="both", expand=True)
        self.manual_status.bind("<MouseWheel>", self._text_wheel)
        self._set_text_widget(self.manual_status, "尚未开始手动运行", FG)

        body = self._collapsible(parent, "manual_actions", "选中地块的可执行动作")
        self.manual_offer_list = tk.Listbox(
            body, height=6, bg=BG, fg=FG, selectbackground=ACCENT, relief="flat",
            font=("Microsoft YaHei", 9), exportselection=False,
            highlightthickness=0, activestyle="none")
        self.manual_offer_list.pack(fill="x", padx=10, pady=2)
        self.manual_offer_list.bind("<<ListboxSelect>>", lambda e: self._manual_preview())

        # ---- the preview box: FIXED height, scrolls internally --------------
        # A 跳格子 preview is four lines; a 巡逻 preview with its swept-tile list
        # and three 未封板 notes is twenty. As a Label those two laid out to
        # different heights and 执行选中动作 moved between them. A Text with a
        # height in LINES never resizes to its content, so long previews scroll
        # and short ones leave the box exactly as tall.
        self.manual_preview_host = tk.Frame(body, bg=PANEL)
        self.manual_preview_host.pack(fill="x", padx=10, pady=2)
        self.manual_preview = tk.Text(self.manual_preview_host, height=PREVIEW_LINES,
                                      bg=BG, fg=MUTED, wrap="word", relief="flat",
                                      font=("Consolas", 9), padx=6, pady=4,
                                      highlightthickness=0)
        pv_sb = tk.Scrollbar(self.manual_preview_host, command=self.manual_preview.yview,
                             width=10)
        self.manual_preview.configure(yscrollcommand=pv_sb.set)
        pv_sb.pack(side="right", fill="y")
        self.manual_preview.pack(side="left", fill="both", expand=True)
        self.manual_preview.bind("<MouseWheel>", self._text_wheel)
        self._set_text_widget(self.manual_preview, "点击地图选择地块", MUTED)

        # ---- the footer: the button, alone, in its own container ------------
        # Nothing else may be packed here. Everything above it is fixed-height,
        # so its vertical position is a function of the section layout only --
        # never of what the engine had to say about the selected action.
        self.manual_execute_footer = tk.Frame(body, bg=PANEL)
        self.manual_execute_footer.pack(fill="x")
        self.manual_execute_button = tk.Button(
            self.manual_execute_footer, text="执行选中动作", command=self._manual_execute,
            bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9, "bold"),
            activebackground=ACCENT)
        self.manual_execute_button.pack(fill="x", padx=10, pady=(4, 2))

        # ---- 巡逻 ---------------------------------------------------------
        # Patrol is the only source of 征服积分, and 征服积分 is the only thing
        # that pays a 远征商人.  It gets its own section because reproducing a
        # Day-1 gold box is exactly a question of whether the points arrived.
        body = self._collapsible(parent, "manual_patrol", "巡逻 / 征服积分")
        self.manual_patrol_frame = tk.Frame(body, bg=PANEL)
        self.manual_patrol_frame.pack(fill="x")
        self.manual_patrol_info = tk.Label(body, text="先开始一次手动运行。", bg=PANEL,
                                           fg=MUTED, anchor="w", justify="left",
                                           font=("Consolas", 9), padx=10, wraplength=228)
        self.manual_patrol_info.pack(fill="x")

        body = self._collapsible(parent, "manual_day", "周任务 / 队伍 / 天")
        self.manual_weekly_frame = tk.Frame(body, bg=PANEL)
        self.manual_weekly_frame.pack(fill="x")
        self.manual_team_frame = tk.Frame(body, bg=PANEL)
        self.manual_team_frame.pack(fill="x")
        tk.Button(body, text="定位到当前队伍", command=self._manual_focus_team, bg=BG,
                  fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=1)
        tk.Button(body, text="结束当天 -> 次日 05:00", command=self._manual_end_day, bg=BG,
                  fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=2)

        body = self._collapsible(parent, "manual_undo", "撤销 / 保存")
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x", padx=10)
        for txt, cmd in (("撤销", self._manual_undo), ("重做", self._manual_redo),
                         ("重置", self._manual_reset)):
            tk.Button(row, text=txt, command=cmd, bg=BG, fg=FG, relief="flat", width=6,
                      font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(
                          side="left", padx=2)
        tk.Label(body, text="运行名称（simulator_runs/）", bg=PANEL, fg=MUTED, anchor="w",
                 justify="left", wraplength=228,
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x", pady=(6, 0))
        self.manual_name_var = tk.StringVar(value="manual_day7_up_validation")
        tk.Entry(body, textvariable=self.manual_name_var, bg=BG, fg=FG,
                 insertbackground=FG, relief="flat").pack(fill="x", padx=10, pady=2)
        row2 = tk.Frame(body, bg=PANEL)
        row2.pack(fill="x", padx=10, pady=2)
        for txt, cmd in (("保存运行", self._manual_save), ("导出动作", self._manual_export)):
            tk.Button(row2, text=txt, command=cmd, bg=BG, fg=FG, relief="flat", width=9,
                      font=("Microsoft YaHei", 9), activebackground=ACCENT).pack(
                          side="left", padx=2)

        # Folded by default: nine entry boxes are what a person fills in when the
        # recording finally shows a number, not while they are walking the route.
        # Folding it does NOT clear it -- the StringVars outlive the packing, and
        # a test holds that.
        body = self._collapsible(parent, "manual_checkpoint", "记录视频检查点",
                                 expanded=False)
        self.checkpoint_vars = {}
        for key, label in (("label", "名称 / 视频时间"), ("rank_exp", "视频令状经验"),
                           ("food", "视频粮草"), ("action", "视频行动次数"),
                           ("position", "视频队伍位置"), ("level", "视频等级"),
                           ("conquest_points", "视频征服积分"),
                           ("flying_remaining", "视频飞雷神剩余"),
                           ("weekly_claimed", "视频周任务已领"),
                           ("free_patrol", "视频每日巡逻令旗")):
            tk.Label(body, text=label, bg=PANEL, fg=MUTED, anchor="w",
                     font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
            var = tk.StringVar()
            self.checkpoint_vars[key] = var
            tk.Entry(body, textvariable=var, bg=BG, fg=FG, insertbackground=FG,
                     relief="flat").pack(fill="x", padx=10, pady=1)
        tk.Button(body, text="记录检查点", command=self._manual_add_checkpoint, bg=BG,
                  fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(4, 2))
        tk.Label(body, text="观测目标经验（仅显示，不参与任何计算）", bg=PANEL, fg=MUTED,
                 anchor="w", justify="left", wraplength=228,
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x", pady=(6, 0))
        self.target_exp_var = tk.StringVar()
        tk.Entry(body, textvariable=self.target_exp_var, bg=BG, fg=FG,
                 insertbackground=FG, relief="flat").pack(fill="x", padx=10, pady=2)
        tk.Button(body, text="设定观测目标", command=self._manual_set_target, bg=BG, fg=FG,
                  relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=(0, 6))

    def _build_validation_panel(self, parent) -> None:
        """验证记录 / SAVED MANUAL ROUTES.

        Loading a saved run REPLAYS its stored actions through the current
        engine rather than restoring the state it was saved with.  If the rules
        moved underneath it, that is a finding, and the panel says so instead of
        showing a number this build no longer produces.
        """
        body = self._collapsible(parent, "validation_files", "已保存的手动验证运行", top=0)
        tk.Label(body, text="文件（simulator_runs/）", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8), padx=10).pack(fill="x")
        self.manual_picker = ttk.Combobox(body, textvariable=self.manual_file_var,
                                          state="readonly", values=self._manual_files())
        self.manual_picker.pack(fill="x", padx=10, pady=2)
        for txt, cmd in (("载入并按当前规则重放", self._manual_load),
                         ("刷新文件列表", self._manual_refresh_files)):
            tk.Button(body, text=txt, command=cmd, bg=BG, fg=FG, relief="flat",
                      font=("Microsoft YaHei", 9),
                      activebackground=ACCENT).pack(fill="x", padx=10, pady=1)
        self.manual_load_msg = tk.Label(body, text="", bg=PANEL, fg=MUTED, anchor="w",
                                        justify="left", font=("Consolas", 9), padx=10,
                                        wraplength=228)
        self.manual_load_msg.pack(fill="x", pady=(4, 0))
        tk.Label(body,
                 text=("载入后会切换到「手动模拟」继续，\n"
                       "并在「验证」页显示检查点与首个分歧。"),
                 bg=PANEL, fg=MUTED, anchor="w", justify="left",
                 font=("Microsoft YaHei", 8), padx=10, wraplength=228).pack(fill="x")

    @staticmethod
    def _set_text_widget(widget, text: str, colour: str) -> None:
        """Replace a read-only Text's contents. Presentation only.

        The widget is left `disabled` so the box cannot be typed into -- there is
        no path by which a person edits a preview into saying something the
        engine did not.
        """
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled", fg=colour)
        widget.yview_moveto(0.0)

    def _text_wheel(self, event):
        """Scroll the box under the cursor, not the whole left column."""
        event.widget.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def preview_text(self) -> str:
        """What the preview box currently shows. For tests and captures."""
        return self.manual_preview.get("1.0", "end-1c")

    def status_text(self) -> str:
        return self.manual_status.get("1.0", "end-1c")

    def _manual_msg(self, text: str):
        self._set_text_widget(self.manual_status, text[:1400], FG)

    def _sim_data(self):
        return self.engine.data if getattr(self, "engine", None) is not None else self.data

    def _season_tag(self) -> str:
        d = self._sim_data()
        sid = int(d.season.get("season_id", 24))
        mid = int(d.map.get("map_id", 28))
        return f"S{sid} / Map{mid}"

    def _manual_start(self):
        try:
            food = int(self.food_var.get())
        except ValueError:
            default_food = self.engine.initial_state().food if getattr(self, "engine", None) is not None else 6800
            self._manual_msg(f"起始粮草必须是整数（0购买理论口径为 {default_food}）")
            return
        try:
            self.session = ManualSession(self.engine, starting_food=food,
                                         title=self.manual_name_var.get().strip())
        except Exception as exc:
            self._manual_msg(f"无法开局：{exc}")
            return
        self._autoenable_layer("occupied")
        self._autoenable_layer("legal")
        team = self.session.state.teams[0]
        self.focus_tile(team.tile_id)
        self._manual_refresh(f"已从 {self._season_tag()} 正式开局（第 1 天，起始粮草 {food}）。")

    def _manual_reset(self):
        self.session = None
        self.pending_offers = []
        self._manual_refresh("手动运行已清除。")

    def _manual_offers_for_selection(self) -> list:
        """What the selected team could try on the selected tile.

        Both legal and illegal offers, because a validator needs to be told WHY
        the model refuses something the video clearly does.
        """
        if self.session is None or not self.selected:
            return []
        return tile_offers(self.session, self.selected)

    def _manual_fill_offers(self):
        box = self.manual_offer_list
        box.delete(0, "end")
        self.pending_offers = self._manual_offers_for_selection()
        for offer in self.pending_offers:
            mark = "" if offer.legal else "✗ "
            scarce = f"  ⚠{offer.consumes_scarce}" if offer.consumes_scarce else ""
            # v24: alternatives are indented behind an arrow, so the primary
            # action reads as the primary action at a glance rather than being
            # merely first. `_resolve_same_target` has already ordered them and
            # attached the reason, which the preview spells out on selection.
            lead = "  ↳ " if getattr(offer, "is_alternative", False) else ""
            box.insert("end", f"{lead}{mark}{offer.label}{scarce}")
        if self.pending_offers:
            box.selection_set(0)
        self._manual_preview()

    def _manual_selected_offer(self):
        sel = self.manual_offer_list.curselection()
        if not sel or sel[0] >= len(self.pending_offers):
            return None
        return self.pending_offers[sel[0]]

    def _manual_preview(self):
        """Show exactly what would change -- computed by the engine, on a clone."""
        offer = self._manual_selected_offer()
        if offer is None:
            self._set_text_widget(
                self.manual_preview,
                "点击地图选择地块，再选择动作。" if self.session else "先开始一次手动运行。",
                MUTED)
            return
        self._set_text_widget(self.manual_preview, offer.summary(),
                              FG if offer.legal else WARN)

    def _manual_execute(self):
        offer = self._manual_selected_offer()
        if offer is None:
            self._manual_msg("请先选择一个动作。")
            return
        if not offer.legal:
            self._manual_msg(f"不可执行：{offer.reason_cn}\n[{offer.reason}]\n"
                             f"引擎说明：{offer.preview.message}")
            return
        kw = {"allow_gaps": True} if offer.action.kind is ActionKind.TELEPORT else {}
        if offer.action.kind is ActionKind.CLAIM_WEEKLY:
            kw = {"amount": offer.action.amount}
        try:
            entry = self.session.execute(offer.action, **kw)
        except ManualError as exc:
            self._manual_msg(f"不可执行：{exc.reason_cn}\n[{exc.reason}]\n"
                             f"引擎说明：{exc.message}")
            return
        note = ""
        if entry.team_unlocked:
            tid, spawn = entry.team_unlocked
            note = (f"\n★ 队伍 T{tid + 1} 解锁！出生于 {spawn}，"
                    f"初始行动 {self.session.state.team(tid).action_times}")
        if entry.accessory_added:
            note += f"\n★ 获得饰品地块 {list(entry.accessory_added)}"
        if entry.merchant_traded is not None:
            note += f"\n★ 远征商人（金箱子）{entry.merchant_traded}"
        self._manual_refresh(entry.one_line() + note)

    def _manual_fill_weekly(self):
        for child in self.manual_weekly_frame.winfo_children():
            child.destroy()
        for child in self.manual_team_frame.winfo_children():
            child.destroy()
        if self.session is None:
            return
        # One button per DISTINCT atomic reward item. Never a "claim 300"
        # button: 300 is a subset sum, not a reward, and offering it would hide
        # the atomicity the weekly model exists to preserve.
        for offer in weekly_offers(self.session):
            tk.Button(self.manual_weekly_frame, text=offer.label,
                      command=lambda o=offer: self._manual_run(o), bg=BG, fg=FG,
                      relief="flat", font=("Microsoft YaHei", 9),
                      activebackground=ACCENT).pack(fill="x", padx=10, pady=1)
        for offer in team_offers(self.session):
            tk.Button(self.manual_team_frame,
                      text=offer.label + ("" if offer.legal else "（未解锁）"),
                      command=lambda o=offer: self._manual_run(o), bg=BG, fg=FG,
                      relief="flat", font=("Microsoft YaHei", 9),
                      activebackground=ACCENT).pack(fill="x", padx=10, pady=1)

    def _manual_fill_patrol(self):
        """The 巡逻 button and its preview.

        Both come from `simulator.manual.patrol_offers`, which asks the engine
        which tiles it would sweep and previews the transition on a clone. This
        method computes nothing: it has no idea what a patrol is worth, and if it
        did, reproducing a Day-1 gold box here would prove nothing.
        """
        for child in self.manual_patrol_frame.winfo_children():
            child.destroy()
        if self.session is None:
            self.manual_patrol_info.config(text="先开始一次手动运行。", fg=MUTED)
            return
        offer = patrol_offers(self.session)[0]
        tk.Button(self.manual_patrol_frame,
                  text=offer.label if offer.legal else f"{offer.label}（不可执行）",
                  command=lambda o=offer: self._manual_run(o), bg=BG, fg=FG,
                  relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=10, pady=1)
        price = self._sim_data().v10["blocks"]["merchant"]["exchange_price"]["value"]
        points = self.session.state.conquest_points
        gate = (f"征服积分 {points} / 远征商人需要 {price}"
                + ("  ✓ 可交易" if points >= price else f"  还差 {price - points}"))
        self.manual_patrol_info.config(text=gate + "\n" + offer.summary(),
                                       fg=FG if offer.legal else WARN)

    def _manual_run(self, offer):
        """Execute one offer that did not come from the tile list."""
        if not offer.legal:
            self._manual_msg(f"不可执行：{offer.reason_cn}\n引擎说明：{offer.preview.message}")
            return
        kw = ({"amount": offer.action.amount}
              if offer.action.kind is ActionKind.CLAIM_WEEKLY else {})
        try:
            entry = self.session.execute(offer.action, **kw)
        except ManualError as exc:
            self._manual_msg(f"不可执行：{exc.reason_cn}\n引擎说明：{exc.message}")
            return
        note = ""
        if entry.team_unlocked:
            tid, spawn = entry.team_unlocked
            note = (f"\n★ 队伍 T{tid + 1} 解锁！出生于 {spawn}，"
                    f"初始行动 {self.session.state.team(tid).action_times}")
        self._manual_refresh(entry.one_line() + note)

    def _manual_focus_team(self):
        """Centre the map on the selected team. Selection only; nothing executes."""
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        state = self.session.state
        self.focus_tile(state.team(state.current_team_id).tile_id)

    def _manual_end_day(self):
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        preview = self.session.preview_end_day()
        before, after = preview.before, preview.after
        refresh = "（含周任务刷新）" if after.weekly_cycle != before.weekly_cycle else ""
        # The Action block is produced by `ManualSession` from the two states the
        # engine itself produced, so what the user confirms here IS what the
        # commit will do. v22: the grant is additive and banks, so "5 + 6 -> 11"
        # is the thing a person following a video has to be able to check.
        detail = (f"第 {before.day} 天 -> 第 {after.day} 天{refresh}\n"
                  f"  粮草 {before.food} -> {after.food} ({preview.food_delta:+d})\n"
                  f"{self.session.action_restore_text(preview)}\n"
                  f"  巡逻令旗 {before.daily_patrol_flags} -> {after.daily_patrol_flags}\n"
                  f"  周任务剩余 {list(after.weekly_pool) or '无'}")
        if not messagebox.askokcancel("结束当天", detail + "\n\n确认结束当天？"):
            return
        entry = self.session.execute(Action(ActionKind.END_DAY))
        summary = self.session.day_summary(before.day)
        if self.session.state.day >= 7:
            # The day the validation targets: show the whole comparison rather
            # than just this day's totals, and open the 验证 tab on it.
            summary = self.session.validation_summary()
            self.notebook.select(self.tab_frames["validation"])
        self._manual_refresh(f"{detail}\n{summary}")

    def _manual_undo(self):
        if self.session is None:
            return
        action = self.session.undo()
        self._manual_refresh("已撤销：" + (str(action) if action else "无可撤销的动作"))

    def _manual_redo(self):
        if self.session is None:
            return
        entry = self.session.redo()
        self._manual_refresh("已重做：" + (entry.one_line() if entry else "无可重做的动作"))

    def _manual_files(self) -> list:
        if not MANUAL_RUNS.is_dir():
            return []
        return sorted(p.name for p in MANUAL_RUNS.glob("*.json"))

    def _manual_refresh_files(self):
        self.manual_picker.config(values=self._manual_files())

    def _manual_save(self):
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        name = (self.manual_name_var.get().strip() or "manual_validation")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = MANUAL_RUNS / f"{name}_{stamp}.json"
        self.session.title = name
        try:
            self.session.save(path)
        except Exception as exc:
            self._manual_msg(f"保存失败：{exc}")
            return
        self._manual_refresh_files()
        self._manual_refresh(f"已保存 {path.name}\n（artifact_kind = MANUAL_VALIDATION_RUN）")

    def _manual_load(self):
        name = self.manual_file_var.get().strip()
        if not name:
            self.manual_load_msg.config(text="请先选择一个文件。")
            return
        path = MANUAL_RUNS / name
        try:
            session, warnings = ManualSession.load(path, self.engine)
        except ManualError as exc:
            # A fingerprint mismatch is offered, never applied silently: the
            # honest choice is the user's, and it is spelled out.
            if messagebox.askokcancel(
                    "规则或数据已变化",
                    f"{exc.message}\n\n要用当前规则重新重放这条路线吗？\n"
                    "（重放结果可能与保存时不同——那正是需要知道的事）"):
                session, warnings = ManualSession.load(
                    path, self.engine, allow_fingerprint_mismatch=True)
            else:
                self.manual_load_msg.config(text=f"未载入：{exc.message}")
                return
        self.session = session
        self.mode.set("手动模拟")
        self._on_mode()
        self._autoenable_layer("occupied")
        msg = f"已载入 {name}（{session.step_count} 步，按当前规则重放）"
        if warnings:
            msg += "\n⚠ " + "\n⚠ ".join(warnings)
        self.manual_load_msg.config(text=msg, fg=WARN if warnings else MUTED)
        self._manual_refresh(msg)

    def _manual_export(self):
        """Write the route to a file, and say exactly where it went.

        v21: this used to put the trace on the clipboard and in a tab, which is
        not something a person can hand to anyone or open tomorrow. It now
        writes `simulator_runs/exports/<name>.txt` -- the readable per-step
        report, derived from the action trace by `ManualSession` -- and puts the
        absolute path where the user will actually read it.
        """
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        name = (self.manual_name_var.get().strip() or self.session.title
                or "manual_route")
        self.session.title = name
        try:
            path = self.session.export_route()
        except OSError as exc:
            self._manual_msg(f"导出失败：{exc}")
            return
        trace = self.session.action_trace_text()
        clip = ""
        try:
            self.clipboard_clear()
            self.clipboard_append(self.session.route_report_text())
            clip = "，并已复制到剪贴板"
        except Exception:
            pass
        self._write_tab("manual",
                        ("动作轨迹 / ROUTE EXPORT\n", "h"),
                        ("已写入文件：\n", "k"), (f"{path}\n\n", None),
                        ("可回放的动作轨迹（docs/UP_VIDEO_ROUTE.md 格式）\n", "h"),
                        (trace + "\n\n", None),
                        ("可读路线报告\n", "h"),
                        (self.session.route_report_text() + "\n", None))
        self.notebook.select(self.tab_frames["manual"])
        self._manual_msg(f"路线已导出到\n{path}\n（可读 TXT{clip}）")

    def _manual_add_checkpoint(self):
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        observed = {}
        for key, var in self.checkpoint_vars.items():
            raw = var.get().strip()
            if not raw or key == "label":
                continue
            try:
                observed[key] = int(raw)
            except ValueError:
                self._manual_msg(f"「{key}」必须是整数，或留空。")
                return
        label = self.checkpoint_vars["label"].get().strip() or "checkpoint"
        cp = self.session.add_checkpoint(label, observed)
        for key, var in self.checkpoint_vars.items():
            if key != "label":
                var.set("")
        self._manual_refresh(cp.render())
        self.notebook.select(self.tab_frames["validation"])

    def _manual_set_target(self):
        """Display only. The target never reaches a transition or a reward."""
        if self.session is None:
            self._manual_msg("先开始一次手动运行。")
            return
        raw = self.target_exp_var.get().strip()
        if not raw:
            self.session.observed_target_exp = None
            self._manual_refresh("已清除观测目标。")
            return
        try:
            self.session.observed_target_exp = int(raw)
        except ValueError:
            self._manual_msg("观测目标经验必须是整数。")
            return
        self._manual_refresh(self.session.target_comparison())

    def _manual_refresh(self, message: str = ""):
        if message:
            self._manual_msg(message + "\n\n" + self._manual_status_text())
        else:
            self._manual_msg(self._manual_status_text())
        self._manual_fill_offers()
        self._manual_fill_weekly()
        self._manual_fill_patrol()
        self._refresh_rails()
        self._refresh_left_scrollregion()
        self._fill_manual_tab()
        self._fill_validation_tab()
        if self.selected:
            self._fill_tile_tab(self.selected)
        self._schedule_redraw()

    def _manual_status_text(self) -> str:
        if self.session is None:
            return "尚未开始手动运行。点击「开始新的手动运行」。"
        d = self._sim_data()
        s = self.session.state
        unlock = {e["team_index"]: e["unlock_level"]
                  for e in d.teams["unlock_levels"]}
        rows = [
            f"第 {s.day} 天  {s.day_phase.value}  {self._season_date(s.day)}",
            f"令状经验 {s.exp}（周任务 {self.session.weekly_exp} / "
            f"地图 {self.session.non_weekly_exp}）  {s.level} 级",
            f"粮草 {s.food}  征服积分 {s.conquest_points}  飞雷神 {s.teleport_scrolls}",
            f"每日巡逻令旗 {s.daily_patrol_flags}  普通巡逻令旗 {s.patrol_flags}  "
            f"（商人需 {d.v10['blocks']['merchant']['exchange_price']['value']} 积分）",
            f"周任务已领 {s.weekly_claimed_total}  本周剩余 {list(s.weekly_pool) or '无'}",
            f"已占领 {len(s.occupied_tiles)}  饰品 "
            f"{len(s.occupied_tiles & self.accessory_tiles)}/12  "
            f"金箱子 {len(s.traded_merchants)}",
            f"首领 {len(s.defeated_bosses)}  历练 {len(s.training_first_cleared)}  "
            f"传送组 {len(s.activated_teleport_groups)}  徽章 {len(s.collected_badges)}",
        ]
        present = {t.team_id for t in s.teams}
        for index in range(d.teams["max_teams"]):
            if index not in present:
                rows.append(f"  T{index + 1} 未解锁（需 {unlock.get(index, '?')} 级）")
                continue
            t = s.team(index)
            mark = "▶" if t.team_id == s.current_team_id else " "
            buffs = "，".join(f"{b.kind}{b.remaining}" for b in t.strategic_buffs
                             if b.remaining > 0) or "无"
            rows.append(f" {mark}T{index + 1} @{t.tile_id} 行动 {t.action_times} "
                        f"增益 {buffs}")
        rows.append(f"步数 {self.session.step_count}"
                    f"{'  可撤销' if self.session.can_undo else ''}"
                    f"{'  可重做' if self.session.can_redo else ''}")
        if self.session.observed_target_exp is not None:
            rows.append(f"观测目标 {self.session.observed_target_exp}  "
                        f"差值 {s.exp - self.session.observed_target_exp:+d}（仅显示）")
        return "\n".join(rows)

    def _season_date(self, day: int) -> str:
        """The real calendar date for a season day, from canonical data."""
        try:
            begin = self.data.season["begin_time_local"].split()[0]
            y, m, d = (int(x) for x in begin.replace("/", "-").split("-")[:3])
            import datetime as _dt
            when = _dt.date(y, m, d) + _dt.timedelta(days=day - 1)
            names = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
            return f"{when.isoformat()} {names[when.weekday()]}"
        except Exception:
            return ""

    def _fill_manual_tab(self):
        if self.session is None:
            self._set_text_widget(self.manual_summary, "尚未开始手动运行", MUTED)
            self._write_tab("manual", ("手动模拟\n", "h"),
                            (f"在左侧点击「开始新的手动运行」，即可从 {self._season_tag()} 的\n"
                             "正式 Day1 开局，逐步复刻一条真实路线。\n"
                             "所有动作都通过与求解器相同的规则引擎执行。\n", None))
            return
        s = self.session
        # The pinned block. Values come from `ManualSession.current_state_text`,
        # which reads the live GameState and the same snapshot the validation
        # checkpoints use -- one source of truth, no arithmetic here.
        self._set_text_widget(self.manual_summary,
                              f"当前状态 · {s.title or '未命名'}\n"
                              + s.current_state_text(), FG)
        chunks: list = [(f"手动模拟 · {s.title or '未命名'}\n", "h")]

        def line(k, v, tag=None):
            chunks.append((f"{k:<16s}", "k"))
            chunks.append((f"{v}\n", tag))

        line("令状经验总计", f"{s.state.exp}")
        line("其中周任务", f"{s.weekly_exp}")
        line("其中非周任务", f"{s.non_weekly_exp}")
        chunks.append(("\n经验来源分解\n", "h"))
        for source, amount in sorted(s.exp_breakdown().items(), key=lambda kv: -kv[1]):
            line(EXP_SOURCE_CN.get(source, source), amount)
        if s.war_merit_bonus_exp:
            line("其中战勋加成", s.war_merit_bonus_exp)
        if not s.exp_breakdown_is_complete():
            chunks.append(("分解与总计不符——这是一个缺陷，请报告。\n", "warn"))

        # v23: NEWEST DAY FIRST. By Day 5 the chronological listing meant
        # scrolling past four days of history to see what had just happened,
        # every single refresh. Only the day GROUPS are reversed -- inside a day
        # the actions stay in the order they were executed, because that order
        # is the information.
        #
        # `log_by_day` is a view over the log. The stored trace is untouched:
        # export, replay, save/load and every sequence number still read
        # `s.log` forwards, and reversing that array to make a panel read nicely
        # would break replay.
        groups = s.log_by_day(newest_first=True, include_day=s.state.day)
        chunks.append((f"\n动作日志（{s.step_count} 步，最新的一天在最上）\n", "h"))
        for day, entries in groups:
            marker = "  ← 当前" if day == s.state.day else ""
            chunks.append((f"\nDay {day}{marker}\n", "k"))
            for entry in entries:
                tag = "warn" if entry.unknown_ids else None
                chunks.append((entry.one_line() + "\n", tag))
        chunks.append(("\n" + s.day_summary() + "\n", None))
        # C5: hold the user's position on an ordinary refresh, and return to the
        # top -- which is now the newest day -- when a new day appears. No
        # `see("end")`: the end is the OLDEST day now, and jumping there on every
        # action is what this change exists to stop.
        day_count = len(groups)
        keep = day_count == getattr(self, "_manual_log_days", None)
        offset = self.tabs["manual"].yview()[0] if keep else 0.0
        self._write_tab("manual", *chunks)
        self._manual_log_days = day_count
        self.tabs["manual"].yview_moveto(offset)

    def _fill_validation_tab(self):
        if self.session is None:
            self._write_tab("validation", ("验证\n", "h"),
                            ("手动复刻一条真实路线，并在视频出现数值时记录检查点。\n"
                             "本页会逐项对比，并指出第一个分歧点。\n", None))
            return
        s = self.session
        chunks: list = [("验证检查点\n", "h")]
        if not s.checkpoints:
            chunks.append(("尚未记录检查点。在左侧填入视频显示的数值并「记录检查点」。\n",
                           None))
        for cp in s.checkpoints:
            chunks.append((f"\n{cp.render()}\n", "warn" if not cp.matched else None))
        chunks.append(("\n首个分歧\n", "h"))
        chunks.append((s.divergence_report() + "\n",
                       "warn" if s.first_divergence() else None))
        target = s.target_comparison()
        if target:
            chunks.append(("\n观测目标（仅显示）\n", "h"))
            chunks.append((target + "\n", None))
            chunks.append(("此数值不参与任何转移或奖励计算。\n", "k"))
        self._write_tab("validation", *chunks)
