"""Right-hand inspector notebook tabs (tile, entity, route, compare, rules, evidence)."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk

from rules_engine import ActionKind
from rules_engine.movement import MovementFamily
from simulator.manual import EXP_SOURCE_CN, legal_targets, tile_offers
from simulator.theme import (
    ACCENT, ACTION_CN, BG, EVIDENCE_CN, FG, MANUAL_SUMMARY_LINES, MUTED, PANEL,
    STATUS_CN, STATUS_NOTE_CN, SWEEP_CN, TYPE_STYLE, UNRESOLVED_TEXT,
    V12_STATUS_CN, WARN, ev_cn,
)
from solver.core.result import PROVEN_STATUSES


class InspectorTabsMixin:
    """Right notebook panel builders and tab renderers mixed into Simulator App."""

    def _build_right(self, parent) -> None:
        head = tk.Frame(parent, bg=PANEL)
        head.pack(fill="x")
        tk.Button(head, text="▶", command=self._toggle_right, bg=BG, fg=ACCENT,
                  relief="flat", width=3, font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(side="left", padx=4, pady=3)
        tk.Label(head, text="信息 / 动作", bg=PANEL, fg=MUTED, anchor="w",
                 font=("Microsoft YaHei", 8)).pack(side="left")
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        self.notebook = nb
        self.tabs = {}
        self.tab_frames = {}
        for key, label in (("tile", "地块"), ("entity", "特殊地块"), ("manual", "手动"),
                           ("validation", "验证"), ("route", "求解路线"),
                           ("compare", "路线比较"),
                           ("evidence", "证据"), ("rules", "规则"), ("unknowns", "未知项")):
            frame = tk.Frame(nb, bg=PANEL)
            nb.add(frame, text=label)
            if key == "manual":
                self.manual_summary = tk.Text(
                    frame, height=MANUAL_SUMMARY_LINES, bg=BG, fg=FG, wrap="word",
                    relief="flat", font=("Consolas", 9), padx=8, pady=4,
                    highlightthickness=0)
                self.manual_summary.tag_configure(
                    "h", foreground=ACCENT, font=("Consolas", 10, "bold"))
                self.manual_summary.configure(state="disabled")
                self.manual_summary.pack(fill="x", side="top")
                tk.Frame(frame, bg=ACCENT, height=1).pack(fill="x", side="top")
            elif key == "route":
                host = tk.Frame(frame, bg=BG)
                host.pack(fill="x", side="top")
                self.route_current_step = tk.Text(
                    host, height=15, bg=BG, fg=FG, wrap="word", relief="flat",
                    font=("Consolas", 9), padx=8, pady=4, highlightthickness=0)
                rsb = tk.Scrollbar(host, command=self.route_current_step.yview, width=10)
                self.route_current_step.configure(yscrollcommand=rsb.set)
                rsb.pack(side="right", fill="y")
                self.route_current_step.pack(side="left", fill="both", expand=True)
                self.route_current_step.configure(state="disabled")
                tk.Frame(frame, bg=ACCENT, height=1).pack(fill="x", side="top")

            wrap_mode = "none" if key == "compare" else "word"
            txt = tk.Text(frame, bg=PANEL, fg=FG, wrap=wrap_mode, relief="flat",
                          font=("Consolas", 9), padx=8, pady=6)
            sb = tk.Scrollbar(frame, command=txt.yview)
            if key == "compare":
                xsb = tk.Scrollbar(frame, orient="horizontal", command=txt.xview)
                txt.configure(yscrollcommand=sb.set, xscrollcommand=xsb.set)
                sb.pack(side="right", fill="y")
                xsb.pack(side="bottom", fill="x")
            else:
                txt.configure(yscrollcommand=sb.set)
                sb.pack(side="right", fill="y")
            txt.pack(fill="both", expand=True)
            txt.tag_configure("h", foreground=ACCENT, font=("Consolas", 10, "bold"))
            txt.tag_configure("k", foreground=MUTED)
            txt.tag_configure("warn", foreground=WARN)
            self.tabs[key] = txt
            self.tab_frames[key] = frame

        tk.Button(parent, text="高亮影响范围 / 传送目标", command=self._highlight_from_selection,
                  bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9),
                  activebackground=ACCENT).pack(fill="x", padx=8, pady=4)

        self._fill_rules_tab()
        self._fill_unknowns_tab()
        self._fill_route_tab()

    def _write_tab(self, key, *chunks):
        widget = self.tabs[key]
        widget.config(state="normal")
        widget.delete("1.0", "end")
        for text, tag in chunks:
            widget.insert("end", text, tag)
        widget.config(state="disabled")

    @staticmethod
    def _cost_str(cost: dict) -> str:
        if not cost or cost.get("value") is None:
            if cost and cost.get("by_level"):
                per = "  ".join(f"{k}级={v}" for k, v in sorted(cost["by_level"].items()))
                return f"按等级：{per}   {ev_cn(cost.get('status'))}"
            return f"{UNRESOLVED_TEXT} {ev_cn((cost or {}).get('status'))}"
        return f"{cost['value']}   {ev_cn(cost.get('status'))}"

    def _fill_tile_tab(self, tid: int):
        info = self.engine.get_tile_info(tid)
        t = self.data.tiles[tid]
        base_cost = self.engine.base_challenge_cost(t)
        rows = [
            ("地块 ID", tid),
            ("游戏坐标", f"第 {t.row} 行 第 {t.col} 列   (gridId = 行×100 + 列)"),
            ("服务器 bitset 下标", info["bitset_index"]),
            ("推导轴坐标 (q,r)", f"{info['derived_axial']['q']}, {info['derived_axial']['r']}"),
            ("底图像素", f"{info['derived_image_pixel']['x']:.0f}, {info['derived_image_pixel']['y']:.0f}"),
            ("地图 ID", info["map_id"]),
            ("赛季", self.data.season["season_id"]),
            ("等级", t.level if t.level is not None else "不适用（屏障）"),
            ("类型", f"{t.type} － {t.type_name_cn}"),
            ("可通行", "是" if t.walkable else "否"),
            ("屏障", "是" if t.is_barrier else "否"),
            ("连通区域", self._region_of(tid)),
            ("参数 args", f"{list(t.args)}  含义={info.get('args_meaning')}"),
            ("相邻地块", ", ".join(map(str, t.normal_neighbors)) or "－"),
            ("　可通行相邻", ", ".join(map(str, t.normal_neighbors_walkable)) or "－"),
        ]
        if t.type == 305:
            tp = info["teleport"]
            rows += [("传送目标", tp["destination_tile_id"]),
                     ("目标坐标", f"第 {tp['destination_game_coordinate']['row']} 行 "
                                  f"第 {tp['destination_game_coordinate']['col']} 列"),
                     ("方向性", tp["directionality"])]
        rows += [
            ("挑战粮草（基础）", self._cost_str(base_cost)),
            ("占领行动次数", self._cost_str(info["occupy_action_cost"])),
            ("状态转移", self._open_transition(info["occupy_action_cost"])),
            ("移动粮草", "未占领 50 ／ 已占领 10 每格；集齐八卦徽章后为 40 ／ 8"),
            ("首次远征令状经验", self.engine.base_tile_exp(t) if self.engine.base_tile_exp(t) is not None else "－"),
            ("奖励池", f"{t.reward_pool_id}  {info.get('reward_pool_desc') or ''}"),
        ]
        if info.get("reward_pool_contents"):
            rows.append(("奖励池内容",
                         ", ".join(f"{e['ItemID']}×{e['ItemCount']}" for e in info["reward_pool_contents"])))
        if info.get("affected_by_watchtowers"):
            rows.append(("受瞭望塔影响", ", ".join(map(str, info["affected_by_watchtowers"]))))
            rows.append(("瞭望塔效果", "占领该塔期间，本格敌人体/忍/防/抗 降低 50%"))
        if t.badge_id:
            rows.append(("本格徽章", f"{t.badge_id} {info['badge']['name']}"))
        if t.buff_id:
            rows.append(("试炼增益", f"{t.buff_id} {info['trial']['buff_title']}"))
        if info.get("show_ornament"):
            rows.append(("饰品掉落", info["show_ornament"]))

        out = [(f"地块 {tid}\n", "h")]
        if self.session is not None:
            # v20 task 22: in 手动模拟 the identity, the legality and the actions
            # come FIRST. The registration / bitset / axial rows are reference
            # data, and burying the Execute list under twenty of them is what
            # made following a video tiring.
            out.append((f"{'游戏坐标':<14s}", "k"))
            out.append((f"第 {t.row} 行 第 {t.col} 列\n", None))
            out.append((f"{'类型 / 等级':<14s}", "k"))
            out.append((f"{t.type_name_cn}  "
                        f"{('Lv' + str(t.level)) if t.level is not None else '－'}\n", None))
            out.append(("\n手动模拟 · 当前可执行动作\n", "h"))
            out.extend(self._manual_tile_chunks(tid))
            out.append(("\n地块参考数据\n", "h"))
        elif self.sim_state:
            out.append(("\n本次行动预览（当前模拟状态）\n", "h"))
            out.extend(self._preview_chunks(tid))
            out.append(("\n地块参考数据\n", "h"))
        for k, v in rows:
            out.append((f"{k:<14s}", "k"))
            tag = "warn" if isinstance(v, str) and UNRESOLVED_TEXT in v else None
            out.append((f"{v}\n", tag))
        self._write_tab("tile", *out)

    def _manual_tile_chunks(self, tid: int):
        """What the selected team can do here, and what it would cost.

        Every number comes from a `ManualSession` preview, which is an actual
        engine transition on a clone. Nothing on this page is computed here.
        """
        session = self.session
        state = session.state
        team = state.team(state.current_team_id)
        occupied = tid in state.occupied_tiles
        reachable = tid in legal_targets(session)
        out = [
            (f"{'当前队伍':<14s}", "k"),
            (f"T{team.team_id + 1} @{team.tile_id}  行动 {team.action_times}\n", None),
            (f"{'是否已占领':<14s}", "k"), ("是\n" if occupied else "否\n", None),
            (f"{'可到达':<14s}", "k"),
            ("是\n" if reachable else "否（不在本队伍当前的可行目标内）\n", None),
        ]
        if tid in self.accessory_tiles:
            out += [(f"{'饰品地块':<14s}", "k"), ("是（占领后 +1 饰品）\n", None)]
        for offer in tile_offers(session, tid):
            out.append((f"\n{offer.summary()}\n", None if offer.legal else "warn"))
        return out

    def _preview_chunks(self, tid: int):
        """Route / Move / Challenge / discounts / final, each with its confidence."""
        s = self.sim_state
        team = s.team(s.current_team_id)
        t = self.data.tiles[tid]
        out = []

        def line(k, v, tag=None):
            out.append((f"{k:<14s}", "k"))
            out.append((f"{v}\n", tag))

        adjacent = tid in self.data.tiles[team.tile_id].normal_neighbors_walkable
        line("当前队伍", f"T{team.team_id + 1} @ {team.tile_id}，行动次数 {team.action_times}")
        if tid == team.tile_id:
            line("路线", "已在该格")
            move = 0
        elif adjacent:
            move = self.engine.move_food_cost(s, tid)
            line("路线", f"{team.tile_id} → {tid}（相邻一步）")
            line("移动粮草", f"{move}   {'已占领' if tid in s.occupied_tiles else '未占领'}")
        else:
            line("路线", "非相邻，需多步移动（模拟器逐步执行）")
            move = None
        bagua = self.engine.has_bagua(s)
        supply = team.buff("兵粮")
        line("八卦徽章", "已集齐 －20%" if bagua else "未集齐")
        line("兵粮增益", f"剩余 {supply.remaining} 次，挑战 －40%" if supply else "无")
        if tid in s.occupied_tiles and t.type != 901:
            line("占领消耗", "已占领，不再重复结算")
        else:
            cost, b = self.engine.challenge_cost(s, team, t)
            if cost is None:
                line("挑战粮草", f"{UNRESOLVED_TEXT} [{b.gaps[0].unknown_id}]", "warn")
            else:
                line("挑战粮草", f"基础 {b.base_challenge} → 最终 {cost}"
                                 f"（八卦 {b.bagua_discount:+.0%}，兵粮 {b.supply_discount:+.0%}）")
            act, waived, agaps = self.engine.occupy_action_cost(team, t)
            if act is None:
                line("行动次数", f"{UNRESOLVED_TEXT} [{agaps[0].unknown_id}]", "warn")
            else:
                line("行动次数", f"-{act}" + ("（迅疾免除）" if waived else ""))
            base_exp = self.engine.base_tile_exp(t)
            wm = team.buff("战勋")
            if base_exp is None:
                line("远征令状经验", "－")
            elif wm:
                line("远征令状经验", f"基础 {base_exp} ＋战勋 40% → {int(round(base_exp * 1.4))}"
                                     f"（战勋适用范围未闭环 [UNK-WAR-MERIT-SCOPE]）", "warn")
            else:
                line("远征令状经验", f"{base_exp}")
            if move is not None and cost is not None:
                line("合计粮草", f"{move + cost}")
        return out

    @staticmethod
    def _open_transition(cost: dict) -> str:
        """A closed number can still sit inside an unresolved transition."""
        unk = (cost or {}).get("open_transition")
        if not unk:
            return "已闭环"
        return f"{UNRESOLVED_TEXT}：该地块的完整状态转移尚未闭环 [{unk}]"

    def _region_of(self, tid: int) -> str:
        raw = self.data.tiles[tid].raw
        idx = raw.get("region_index")
        if idx is None:
            return "无（屏障）"
        return f"普通连通区域 {idx}（{raw.get('region_size')} 格）"

    def _fill_entity_tab(self, tid: int):
        d = self.data
        chunks = []

        def block(title, rows):
            chunks.append((f"\n{title}\n", "h"))
            for k, v in rows:
                chunks.append((f"{k:<16s}", "k"))
                tag = "warn" if isinstance(v, str) and (UNRESOLVED_TEXT in v or "未闭环" in v
                                                        or "AMBIGUOUS" in v) else None
                chunks.append((f"{v}\n", tag))

        if tid in d.watchtower_by_tile:
            w = d.watchtower_by_tile[tid]
            rows = [
                ("瞭望塔 ID", w["watchtower_id"]), ("地块 ID", w["tile_id"]),
                ("坐标", f"第 {w['game_coordinate']['row']} 行 第 {w['game_coordinate']['col']} 列"),
                ("占领消耗", "100 粮草，1 行动次数"),
                ("静态效果", "影响地块内敌人 体/忍/防/抗 降低 50%"),
                ("增益 ID", w["buff_id"]),
                ("影响地块数", w["affected_tile_count"]),
                ("影响地块", ", ".join(map(str, w["affected_tile_ids"]))),
                ("最大六角距离", w["max_hex_distance_to_targets"]),
                ("作用范围", "全局（与队伍无关）"),
                ("证据", ev_cn(w["effect_evidence"])),
            ]
            sb = d.strategic_buff_for_tile(tid)
            v12map = d.strategic_buffs["v12_tower_buff_map"]
            if sb:
                rows += [
                    ("战略增益", f"{sb['buff']}（{sb['buff_en']}）"),
                    ("持续次数", f"{sb['count']} 次成功占领（塔等级 {sb['tower_level']}）"),
                    ("增益证据", ev_cn(v12map["status"]) + f"　v12 {v12map['section']}"),
                    ("塔等级校验", "与客户端配置一致"
                                   if sb.get("tower_level_agrees_with_client_config") else "不一致"),
                ]
                if sb.get("v10_video_support"):
                    rows.append(("历史视频佐证", f"v10 {sb['v10_video_support']}"))
            else:
                rows += [("战略增益", f"{UNRESOLVED_TEXT}：本塔不在 v12 已闭环映射内 "
                                      f"[UNK-TOWER-STRATEGIC-BUFF-MAP]")]
            block("瞭望塔详情", rows)

        if tid in d.teleport_by_tile:
            e = d.teleport_by_tile[tid]
            block("传送点详情", [
                ("传送 ID", e["teleport_id"]), ("起点", e["source_tile_id"]),
                ("目标", e["destination_tile_id"]),
                ("方向性", e["directionality"]),
                ("激活方式", "首次到达一端即激活整对"),
                ("粮草消耗", e["food_cost"]),
                ("行动次数", f"{UNRESOLVED_TEXT}：首次端点占领 / 远端自动激活 / 后续传送的"
                             f"行动与增益扣次均未闭环 [UNK-TELEPORT-STATE-TRANSITION]"),
                ("实机观察", "激活一端时占领数 +2"),
                ("自动行军", "不支持跨传送点"),
            ])

        if tid in d.boss_by_tile:
            b = d.boss_by_tile[tid]
            block("首领详情", [
                ("首领", b["boss_id"]), ("等级", b["level"]),
                ("战斗 ID", b["custom_battle_id"]),
                ("挑战粮草", f"{b['food_cost']}   {ev_cn('CONFIRMED_TEXT')}"),
                ("行动次数", b["action_cost"]),
                ("远征令状经验", f"{b['rank_exp']}   {ev_cn(b['rank_exp_evidence'])}"),
                ("传送卷轴", "＋1" if b["grants_teleport_scroll"] else "无"),
                ("可跳过战斗", "否"), ("可用助战", "否"),
                ("徽章", b["badge_id"] or "无"),
            ])

        if tid in d.camp_by_tile:
            c = d.camp_by_tile[tid]
            stages = "  ".join(f"{s['stage']}阶段 {s['food']}" for s in c["food_by_season_stage"])
            block("远征营地详情", [
                ("营地", c["camp_id"]), ("等级", c["level"]),
                ("行动次数", "净 ＋1（可超过每日 6 次上限）"),
                ("行动证据", ev_cn(c["action_restore_evidence"])),
                ("粮草（分阶段）", stages),
                ("粮草证据", ev_cn(c["food_by_season_stage_evidence"])),
                ("占领消耗", "0 粮草，0 行动次数"),
                ("可重复", "否，每个营地只能首次触发一次"),
            ])

        if tid in d.medal_by_tile:
            m = d.medal_by_tile[tid]
            block("徽章详情", [
                ("徽章 ID", m["badge_id"]), ("名称", m["name"]),
                ("主题", f"{m['theme_id']} {m['theme_name']}"),
                ("集齐效果", m["theme_collection_effect"]),
                ("说明", m["desc"]),
            ])

        if tid in d.trial_by_tile:
            t = d.trial_by_tile[tid]
            block("试炼场详情", [
                ("增益 ID", t["buff_id"]), ("名称", t["buff_title"]),
                ("效果", t["buff_desc"]),
                ("持续", "当前赛季有效" if not t["buff_round_limit"] else f"{t['buff_round_limit']} 场战斗"),
                ("每队上限", f"{d.buffs['max_buffs_per_team']} 个"),
            ])

        tile = d.tiles[tid]
        if tile.type == 302:
            m = d.v10["blocks"]["merchant"]
            block("远征商人详情（俗称金箱）", [
                ("交易价格", f"{m['exchange_price']['value']} 征服积分"),
                ("移动到该格", "不等于占领；取消交易则该格保持未占领"),
                ("交易成功", f"远征令状经验 ＋{m['on_success']['rank_exp']}，占领数 ＋1，商人消失"),
                ("每格次数", "强证据支持每个节点一次性"),
                ("周任务联动", "消耗 1000 征服积分可完成一项 ＋100 经验周任务"),
                ("限购 / 刷新", f"{UNRESOLVED_TEXT} [UNK-MERCHANT-REFRESH]"),
            ])
        if tile.type == 901:
            tr = d.v10["blocks"]["training"]
            block("历练之地详情", [
                ("粮草消耗", "0"),
                ("行动次数", "0 行动次数时仍可挑战"),
                ("首次满分", f"{tr['first_clear_full_score']['value']} 分 → 基础 "
                             f"{tr['first_clear_base_rank_exp']['value']} 远征令状经验"),
                ("战勋加成", f"{tr['first_clear_with_war_merit']['value']}（520×1.4）"),
                ("重复挑战", "不再获得远征令状经验"),
                ("总得分与经验", "两者是不同字段，必须分别记录"),
                ("非满分档位", f"{UNRESOLVED_TEXT} [UNK-TRAINING-SCORE-TABLE]"),
            ])

        if not chunks:
            chunks = [("本地块没有特殊实体。\n", "k")]
        self._write_tab("entity", *chunks)

    def _fill_evidence_tab(self, tid: int):
        d = self.data
        t = d.tiles[tid]
        srcs = d.knowledge_base["evidence_sources"]
        chunks = [("本地块的证据链\n", "h")]
        used = ["SRC_MAPCONFIG", "SRC_LUA_GRIDITEM", "SRC_LUA_MODEL", "SRC_REFERENCE_IMAGE"]
        if t.type in (201, 202):
            used.append("SRC_V10_VIDEO")
        if t.type == 305:
            used.append("SRC_LUA_GRIDINFO")
        if t.type == 304:
            used += ["SRC_TOWERCONFIG", "SRC_BUFFCONFIG", "SRC_V10_VIDEO"]
        if t.type == 306:
            used.append("SRC_V10_SCREENSHOT")
        if t.badge_id:
            used.append("SRC_BADGECONFIG")
        if t.reward_pool_id:
            used.append("SRC_REWARDPOOL")
        if t.type in (202, 203, 303, 306, 901):
            used += ["SRC_GRIDSUMMARY", "SRC_RULE270"]
        for sid in dict.fromkeys(used):
            s = srcs.get(sid)
            if not s:
                continue
            chunks.append((f"\n{sid}  [{s['status']}]  {EVIDENCE_CN.get(s['status'], '')}\n", "h"))
            chunks.append((f"  来源文件 : {s['raw_file']}\n", None))
            chunks.append((f"  记录     : {s.get('container', '')}\n", None))
            if s.get("decoder"):
                chunks.append((f"  解码方式 : {s['decoder']}\n", None))
            if s.get("extracted_to"):
                chunks.append((f"  产出     : {s['extracted_to']}\n", None))
        chunks.append(("\n原始配置行\n", "h"))
        keep = ("tile_id", "type", "level", "args", "reward_pool_id", "badge_id", "buff_id",
                "apperance_type", "decoration_type", "addition_type", "grid_ninja",
                "info_dialog_ninja", "show_ornament")
        chunks.append((json.dumps({k: v for k, v in t.raw.items() if k in keep},
                                  ensure_ascii=False, indent=1) + "\n", None))
        self._write_tab("evidence", *chunks)

    def _fill_route_tab(self):
        """The step information panel.

        Every number here comes from the replay the engine performed, not from a
        snapshot the artifact asserted -- `SolverResult.replay` has already
        checked the two agree, digest by digest, or the artifact would have been
        refused at load time.
        """
        r = self.route
        if r is None:
            # With nothing loaded, list what IS saved -- with each run's
            # objective and status, so a local-horizon benchmark can never be
            # mistaken for a season route just because it scores well.
            chunks: list = [("求解路线\n", "h"),
                            ("在左侧「求解路线」面板选择结果文件并载入。\n"
                             "本页只回放已保存的最佳路线，不会启动搜索。\n", None)]
            saved = self._saved_run_rows()
            if saved:
                chunks.append(("\n已保存的求解结果（solver_outputs/）\n", "h"))
                for name, desc, warn in saved:
                    chunks.append((f"  {name}\n", "k"))
                    chunks.append((f"    {desc}\n", "warn" if warn else None))
            else:
                chunks.append(("\nsolver_outputs/ 下没有结果文件。\n"
                               "在项目目录执行 python -m solver pipeline 运行求解器。\n", "k"))
            self._write_tab("route", *chunks)
            self._sync_route_current_step()
            return
        cn, _colour = STATUS_CN.get(r.status, (r.status, MUTED))
        chunks: list = [(f"{r.run_id}\n", "h")]

        def line(k, v, tag=None):
            chunks.append((f"{k:<14s}", "k"))
            chunks.append((f"{v}\n", tag))

        line("优化目标", "赛季终局（分级）" if r.is_season_objective else "本时域基准（仅经验）")
        if r.is_seed:
            line("结果类型", "可行下界种子 [FEASIBLE_SEED]", "warn")
            chunks.append(("这不是搜索结果，也不是最优解：它只是由较短时域的已验证路线\n"
                           "合法延伸得到的可行下界，用于给搜索一个起始下限。\n", "warn"))
        line("最佳经验", f"{r.best_rank_exp}")
        # Total / weekly / map, separated. A Day-7 incumbent of 1465 with 1000
        # of it weekly is a 465-EXP map route, and that was invisible while only
        # the total was shown.
        line("其中周任务", f"{r.weekly_exp}")
        line("其中地图等", f"{r.non_weekly_exp}（地块 / 首领 / 历练 / 商人）")
        if getattr(r, "imported_source", False):
            line("来源", "已验证路线文件")
            line("引擎回放", "全步通过；最优性未证明")
            line("上界 / 差距", "未提供；不虚构上界")
            line("规则场景", getattr(r, "imported_scenario", "S24_MAP28_DAY1_LV190"))
        else:
            line("可采纳上界", f"{r.upper_bound}")
            line("差距", f"{r.gap}" + (f"（{r.relative_gap:.1%}）" if r.relative_gap else ""))
            line("搜索完成", "是" if r.search_complete else "否（数值仅为下界）")
        line("状态", f"{cn} [{r.status}]",
             None if r.status in PROVEN_STATUSES else "warn")
        line("状态含义", ("已通过 RulesEngine 全步严格校验；未声称全局数学最优"
                        if getattr(r, "imported_source", False)
                        else STATUS_NOTE_CN.get(r.status, "")),
             None if r.status in PROVEN_STATUSES else "warn")
        # v18 Task 36: two different claims, shown as two different lines.
        # Proving maximum Rank EXP does NOT prove the chosen max-EXP route has
        # the most gold boxes or accessories among the routes that tie with it.
        line("经验已证明最优", "是" if r.primary_gap_zero else "否")
        line("分级全部证明", "是" if r.lexicographic_gap_zero else "否（并列集合未穷举）")
        line("原因", r.status_reason)
        line("策略", "，".join(f"{k}={v}" for k, v in sorted(r.policies.items())))
        line("步数", f"{r.step_count}")

        if r.seed_info:
            chunks.append(("\n起始下界种子\n", "h"))
            line("来源", f"{r.seed_info.get('source_artifact')}"
                 f"（第 {r.seed_info.get('source_horizon_days')} 天，"
                 f"{r.seed_info.get('source_rank_exp')} 经验）")
            line("延伸至", f"第 {r.seed_info.get('target_horizon_days')} 天"
                 f"（{r.seed_info.get('extension_strategy')}）")
            line("种子经验", f"{r.seed_info.get('seed_rank_exp')}")
            line("种子状态", f"{r.seed_info.get('status')}")
            chunks.append(("种子只是可行下界；搜索可以用完全不同的前几天路线超越它。\n", "k"))

        chunks.append(("\n分级目标（优先级由高到低）\n", "h"))
        line("1 令状经验", f"{r.best_rank_exp}")
        line("2 金箱子", f"{r.gold_box_metric}"
             + (f"  {list(r.gold_boxes_collected)}" if r.gold_boxes_collected else ""))
        line("3 饰品地块", f"{r.accessory_metric}"
             + (f"  {list(r.accessory_tiles_collected)}" if r.accessory_tiles_collected else ""))
        line("4 周任务已领", f"{r.weekly_claimed_total}（越少越好）")
        chunks.append(("低优先级永远不能换取 1 点令状经验。\n", "k"))

        weekly_rows = [w for w in r.weekly_analysis
                       if "MIN_REQUIRED_CLAIM_TODAY" in w]
        observed = [w for w in r.weekly_analysis if "claimed_on_this_day" in w]
        if weekly_rows or observed:
            chunks.append(("\n周任务经验\n", "h"))
        for w in weekly_rows:
            line("每周上限", f"{w.get('weekly_cap')}")
            line("当前可领取", f"{w.get('CURRENTLY_CLAIMABLE_WEEKLY_EXP')}")
            line("今日最少必需", f"{w.get('MIN_REQUIRED_CLAIM_TODAY')}")
            line("今日最多安全", f"{w.get('MAX_SAFE_CLAIM_TODAY')}")
            line("今日建议领取", f"{w.get('RECOMMENDED_CLAIM_TODAY')}")
            line("可延后", f"{w.get('can_defer')}")
            line("置信度", f"{w.get('confidence')}",
                 None if w.get("confidence") == "EXACT" else "warn")
            chunks.append((f"{w.get('headline', '')}\n", None))
        if observed:
            chunks.append(("按天实际领取（仅描述本路线，不是最小必需值）\n", "k"))
            for w in observed:
                line(f"第 {w['day']} 天", f"领取 {w['claimed_on_this_day']}"
                     f"{'  ' + str(w['claimed_items']) if w['claimed_items'] else ''}"
                     f"，当日结束时剩余 {w.get('unclaimed_at_end_of_day')}", "warn")

        chunks.append(("\n未封板规则的敏感性\n", "h"))
        for f in r.sensitivity:
            mark = "影响结果" if f.load_bearing else "不影响本时域"
            chunks.append((f"{f.unknown_id}\n", "k"))
            chunks.append((f"  {mark}（{f.method}）\n", "warn" if f.load_bearing else None))
            if f.configurations:
                chunks.append((f"  对比：{list(f.configurations)} -> {list(f.values)}\n", None))

        step = self.current_route_step()
        chunks.append(("\n当前步骤\n", "h"))
        if step is None:
            chunks.append(("第 0 步：初始状态，尚未执行任何动作。\n", None))
        else:
            act = ACTION_CN.get(step.action_kind, step.action_kind)
            fam = f"（{step.movement_family}）" if step.movement_family else ""
            line("动作", f"{act}{fam} [{step.action_kind}]")
            line("队伍", f"T{step.team_id + 1}" if step.team_id is not None else "—")
            line("地块", f"{step.source_tile} → {step.target_tile}"
                 if step.target_tile is not None else "—")
            if step.movement_path:
                line("移动路径", " → ".join(str(x) for x in step.movement_path)
                     + f"（{step.movement_steps} 格）")
            if step.move_food is not None:
                line("移动粮草", step.move_food)
            if step.challenge_food is not None:
                line("挑战粮草", step.challenge_food)
            line("粮草", f"{step.food_before} {step.food_delta:+d} → {step.food_after}")
            if step.action_before is not None:
                line("行动次数", f"{step.action_before} -{step.action_spent} → {step.action_after}"
                     + ("（迅疾免除）" if step.action_waived_by_swift else ""))
            line("远征令状经验", f"{step.exp_before} {step.exp_delta:+d} → {step.exp_after}")
            if step.exp_war_merit_bonus:
                line("其中战勋加成", f"基础 {step.exp_base} + 战勋 {step.exp_war_merit_bonus}")
            line("等级", f"{step.level_before} → {step.level_after}")
            line("迅疾", f"{step.swift_before} → {step.swift_after}"
                 if step.swift_before is not None else "—")
            line("兵粮", f"{step.supply_before} → {step.supply_after}"
                 if step.supply_before is not None else "—")
            line("战勋", f"{step.war_merit_before} → {step.war_merit_after}"
                 if step.war_merit_before is not None else "—")
            if step.weekly_claim_amount is not None:
                line("周任务领取", f"+{step.weekly_claim_amount} 经验（原子项，不可拆分）")
                line("本周剩余", list(step.weekly_pool_after) or "无")
                line("本次运行累计领取", f"{step.weekly_claimed_total_after}")
            line("已占领", f"{step.occupied_before} → {step.occupied_after}"
                 + (f"（新增 {list(step.occupied_added)}）" if step.occupied_added else ""))
            if step.merchant_tile is not None:
                # 金箱子 is a SECONDARY objective. The wording says so, because a
                # panel that highlighted the merchant as a prize would suggest a
                # preference the search deliberately does not have: 30 EXP is
                # less than a Lv3 tile's 45.
                line("远征商人 / 金箱子", f"地块 {step.merchant_tile}")
                line("征服积分", f"{step.conquest_points_before} → "
                     f"{step.conquest_points_after}"
                     f"（{step.conquest_points_after - step.conquest_points_before:+d}）")
                line("金箱子累计", f"{step.gold_box_count_after}（次级目标，先保经验）")
            if step.accessory_tiles_taken:
                line("饰品地块", f"{list(step.accessory_tiles_taken)}")
                line("饰品累计", f"{step.accessory_count_after} / 12")
            if step.flying_used:
                line("飞雷神", f"卷轴 {step.teleport_scrolls_before} → "
                     f"{step.teleport_scrolls_after}")
            if step.fixed_teleport_used:
                line("固定传送", f"激活组 {step.teleport_group_activated}")
            if step.team_unlocked:
                tid, spawn = step.team_unlocked
                line("解锁队伍", f"T{tid + 1} 出生于 {spawn}")
            if step.movement_confidence:
                line("证据", step.movement_confidence)
            for ev in step.events:
                chunks.append((f"  · {ev}\n", None))
        self._write_tab("route", *chunks)
        self._sync_route_current_step()
        self._prepend_route_log()

    def _fill_rules_tab(self):
        d = self.data
        chunks = [(f"S24 规则基准（{d.knowledge_base.get('rule_state_version', '')}）\n", "h")]

        def line(k, v, tag=None):
            chunks.append((f"{k:<20s}", "k"))
            chunks.append((f"{v}\n", tag))

        line("赛季时间", f"{d.season['begin_time_local']} → {d.season['end_time_local']}")
        line("地图 ID", d.season["map_id"])
        init = d.levels["initial_state_day1"]
        line("自然开局", f"{init['level']} 级，经验 {init['display']}，"
                         f"队伍1 起始地块 {init['team1_start_tile']}")
        sf = init["starting_food"]
        line("起始粮草", f"{sf['value']} = 基础 {sf['components']['daily_base_day1']}"
                         f" + 种植小屋赛季上限 {sf['components']['planting_hut_season_max']}"
                         f"（0购买理论口径 [{sf['status']}]；"
                         f"实机快照 800 / 3200 仅为账号领取状态）")
        eng_label = self.engine.movement_model.label
        line("升级经验", f"每级 {d.levels['exp_per_level']}，溢出保留")
        line("等级公式", "等级 = floor(总经验 / 100) + 1")
        line("队伍解锁", "1 级 / 20 级 / 60 级（自然经验 1900 / 5900）")
        line("新队出生", d.teams["new_team_spawn"])
        line("每日重置", f"{d.daily_rules['reset_time']}，行动 +{d.season['daily_action_recovery']}，"
                         f"上限 {d.season['max_action_storage']}")
        cal = d.weekly_rules["cycle_calendar"]
        line("每周重置", f"{d.weekly_rules['reset_time']}，周经验上限 "
                         f"{d.weekly_rules['weekly_exp_cap_value']}（需手动逐项领取）；"
                         f"开季首周仅 {cal['days_in_first_cycle']} 天，"
                         f"首次刷新为赛季第 {cal['first_refresh_season_day']} 天")
        line("周经验模型", "离散可领取奖励项，不是可任意切分的 500 经验池；"
                           "当周未领取项目在刷新时作废（v13 36.C）")
        line("周奖励面额", "本赛季各周的面额组合为服务器数据，客户端未下发"
                           "（UNK-WEEKLY-REWARD-ITEMS）；已直接见过 +100 / +200 单项")
        line("移动粮草", "未占领 50，已占领 10/格；八卦集齐后 40 / 8")
        line("移动模型", f"当前模型 {eng_label}：逐格扩张 / 己方领地移动 / 飞雷神 / 固定传送"
                         "为四条互不通用的转移族，成本与合法性各自独立（v13 36.D）。"
                         "跳过战斗与自动行军不是移动族。")
        line("跳格子（已证伪移除）", "跨未占领地块的 GRID_JUMP（跳格子）已于 2026-11-27 通过 "
                                    "S25 Map 29 实机 12 组零消耗询价 100% 证伪并彻底移除。"
                                    "实机唯一长距步行为纯已占领连通图 OWN_TERRITORY_MOVE"
                                    "（八卦后 40 + 8×k_owned），绝不跨越未占领格。")
        line("普通移动连通区", "全图 1452 可走格分为 5 个普通移动连通区"
                               "（932 / 361 / 66 / 50 / 43），8 组固定传送每一组都连接"
                               "两个不同的连通区；起始格 4615 位于 361 格的连通区内")
        line("跳过战斗", "对同一目标格跳过战斗演出的战斗结算选项（战力达标才出现）。"
                         "与移动无关，不跳格子；本项目忽略战力，故对目标函数中性")
        line("自动行军", "沿预设目标路线批量推进，逐格挑战占领，受行动次数限制。"
                         "是批量逐格扩张，不是跳格子")
        bl = d.tile_types["types"]["201"]["occupy_food_cost"]["by_level"]
        line("普通战斗挑战", "  ".join(f"{k}级={v}" for k, v in sorted(bl.items())))
        line("首领挑战", "200 粮草；经验 300 / 500 / 1000")
        line("减耗叠加", "八卦 －20% ＋ 兵粮 －40% ＝ －60%（加法，非乘法）")
        line("战略增益次数", "塔 1 级=5，2 级=8，3 级=10 次成功占领")
        line("时空间传送", f"起始 {d.movement_rules['teleport_scroll']['season_start_count']} 张，"
                           f"最多 {d.movement_rules['teleport_scroll']['max_per_season']} 张，粮草 0")

        v12map = d.strategic_buffs["v12_tower_buff_map"]
        chunks.append(("\n战略增益（迅疾 / 兵粮 / 战勋）－ v12 已全部闭环\n", "h"))
        for m in v12map["mapping"]:
            chunks.append((f"  地块 {m['tile_id']}  {m['buff']}  {m['count']}次  "
                           f"塔{m['tower_level']}级\n", None))
        chunks.append((f"      来源：{ev_cn(v12map['status'])}（v12 {v12map['section']}）；"
                       f"塔等级与客户端配置一致\n", "k"))

        chunks.append(("\n地块类型与消耗\n", "h"))
        for k, v in sorted(d.tile_types["types"].items(), key=lambda x: int(x[0])):
            if not v["count_on_map_28"]:
                continue
            chunks.append((f"  {k:>4s}  {v['name_cn']:<6s} ×{v['count_on_map_28']:<5d}\n", None))
            chunks.append((f"        粮草：{self._cost_str(v['occupy_food_cost'])}\n", "k"))
            chunks.append((f"        行动：{self._cost_str(v['occupy_action_cost'])}\n", "k"))

        chunks.append(("\n状态归属\n", "h"))
        for scope, fields in d.teams["state_ownership"].items():
            chunks.append((f"  {scope}\n", "k"))
            for f in fields:
                chunks.append((f"    · {f}\n", None))
        self._write_tab("rules", *chunks)

    def _fill_unknowns_tab(self):
        u = self.data.unknowns
        sweep = u.get("client_evidence_sweep", {})
        closed_v11 = u.get("closed_by_v11", [])
        closed_v12 = u.get("closed_by_v12", [])
        chunks = [("尚未闭环的规则 － 不做默认值处理\n", "h"),
                  (f"共 {u['count']} 项；v10 已关闭 {u['closed_count']} 项，"
                   f"v11 已关闭 {len(closed_v11)} 项，v12 已关闭/冻结 {len(closed_v12)} 项。\n"
                   "v12 第三十五节是当前唯一权威的 blocker 基准；历史章节仅供证据审计。\n"
                   "模拟器遇到这些规则时会明确显示"
                   f"「{UNRESOLVED_TEXT}」并给出对应 ID。\n\n", "k")]
        v12ev = u.get("v12_client_evidence")
        if v12ev:
            chunks.append((f"v12 四大 blocker 拆包结论（{v12ev['date']}）\n", "h"))
            for uid, status in sorted(u.get("v12_blocker_status", {}).items()):
                chunks.append((f"  {uid}\n", "warn" if status != "CLOSED" else "k"))
                chunks.append((f"      {V12_STATUS_CN.get(status, status)} [{status}]\n", None))
            c = v12ev["client_owns_no_cost_model"]
            chunks.append((f"  关键结论：{c['claim']}\n", "warn"))
            chunks.append((f"      {c['consequence']}\n\n", "k"))
        for x in u["unknowns"]:
            chunks.append((f"[{x['severity']}] {x['id']}\n", "warn"))
            chunks.append((f"  {x['description']}\n", None))
            chunks.append((f"  未闭环原因 : {x['why_unresolved']}\n", "k"))
            chunks.append((f"  影响       : {x['impact']}\n", "k"))
            chunks.append((f"  验证方案   : {x['manual_verification']}\n", "k"))
            ce = x.get("client_evidence_2026_08_19")
            if ce:
                chunks.append((f"  拆包结论   : {SWEEP_CN.get(ce['finding_status'], '')}"
                               f" [{ce['finding_status']}]\n", "k"))
                chunks.append((f"               {ce['finding']}\n", None))
                if ce.get("open_parts"):
                    chunks.append((f"  仍未闭环   : {ce['open_parts']}\n", "warn"))
                if ce.get("server_note"):
                    chunks.append((f"  服务器边界 : {ce['server_note']}\n", "k"))
            chunks.append(("\n", None))

        if sweep:
            chunks.append((f"\n拆包证据扫描（{sweep.get('date', '')}）\n", "h"))
            chunks.append((f"  统计 : {sweep.get('by_status')}\n", "k"))
            gt = sweep.get("strategic_buff_gain_types") or {}
            if gt:
                chunks.append(("  战略增益编号 : "
                               + "、".join(f"{k}={v}" for k, v in sorted(gt.items()))
                               + "  [CONFIRMED_ASSET]\n", None))
            for m in sweep.get("new_mechanics_found", []):
                chunks.append((f"  新发现机制 {m['id']}：{m['title']}\n", "warn"))
                chunks.append((f"     {m['rule_text']}\n", None))
                chunks.append((f"     求解影响 : {m['solver_impact']}  [{m['status']}]\n", "k"))

        if closed_v12:
            chunks.append(("\nv12 已关闭 / 冻结的未知项\n", "h"))
            for x in closed_v12:
                chunks.append((f"  {x['id']}（原 {x['was']}，v12 {x['v12_section']}）\n", "k"))
                chunks.append((f"     {x['resolution']}\n", None))
        if closed_v11:
            chunks.append(("\nv11 已关闭的未知项\n", "h"))
            for x in closed_v11:
                chunks.append((f"  {x['id']}（原 {x['was']}）\n", "k"))
                chunks.append((f"     {x['resolution']}\n", None))
        chunks.append(("\nv10 已关闭的旧未知项\n", "h"))
        for x in u["closed_by_v10"]:
            chunks.append((f"  {x['id']}（原 {x['was']}）\n", "k"))
            chunks.append((f"     {x['resolution']}\n", None))
        chunks.append(("\n来源冲突（均未静默处理）\n", "h"))
        for x in u["discrepancies"]:
            chunks.append((f"  {x['id']}\n", "warn"))
            chunks.append((f"     {x.get('observation') or x.get('handling')}\n", None))
            if x.get("v11_resolution"):
                chunks.append((f"     v11 结论 : {x['v11_resolution']}\n", "k"))
        self._write_tab("unknowns", *chunks)

    def _do_search(self):
        q = self.search_var.get().strip().lower()
        if not q:
            return
        d = self.data
        hits: set[int] = set()
        if q.isdigit() and int(q) in d.tiles:
            hits = {int(q)}
        elif "," in q or "，" in q:
            try:
                r, cc = (int(x) for x in q.replace("，", ",").split(",", 1))
                if r * 100 + cc in d.tiles:
                    hits = {r * 100 + cc}
            except ValueError:
                pass
        elif q.startswith("level") or q.startswith("等级"):
            try:
                lv = int(q.replace("level", "").replace("等级", "").strip())
                hits = {t.tile_id for t in d.tiles.values() if t.level == lv}
            except ValueError:
                pass
        else:
            words = {
                ("boss", "首领"): lambda t: t.type == 202,
                ("watchtower", "tower", "瞭望塔"): lambda t: t.type == 304,
                ("camp", "营地", "粮草帐篷"): lambda t: t.type == 306,
                ("teleport", "传送"): lambda t: t.type == 305,
                ("medal", "badge", "徽章"): lambda t: bool(t.badge_id),
                ("trial", "试炼"): lambda t: t.type == 203,
                ("merchant", "商人", "金箱"): lambda t: t.type == 302,
                ("tablet", "石板", "遗迹"): lambda t: t.type == 303,
                ("lilian", "历练"): lambda t: t.type == 901,
                ("barrier", "屏障"): lambda t: t.type == 101,
                ("battle", "普通战斗"): lambda t: t.type == 201,
            }
            for keys, pred in words.items():
                if any(k in q for k in keys):
                    hits = {t.tile_id for t in d.tiles.values() if pred(t)}
                    break
        self.search_hits = hits
        self.search_info.config(text=f"命中 {len(hits)} 格" if hits else "无匹配")
        if len(hits) == 1:
            self.focus_tile(next(iter(hits)))
        elif hits:
            xs = [self.lat.centre(t)[0] for t in hits]
            ys = [self.lat.centre(t)[1] for t in hits]
            self.cx, self.cy = sum(xs) / len(xs), sum(ys) / len(ys)
        self._schedule_redraw()
