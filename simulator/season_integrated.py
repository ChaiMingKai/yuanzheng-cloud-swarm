"""Archived-season maps in the ORIGINAL S24 Tk simulator layout.

This is intentionally NOT a second UI. It reuses App._build_ui, App's sidebar,
notebook, map interaction, search, overlays, scrollbars, and window geometry.
Only season-scoped data, dynamic parameter controls, and evidence-backed
presentation change.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from rules_engine.data import Tile
from rules_engine.season_archive import ArchiveSeason, load_archive
from simulator.app import App
from simulator.theme import ACCENT, BG, FG, MUTED, PANEL, TYPE_STYLE, WARN
from simulator.season_viewer import find_reference_image
from simulator.season_map_assets import ASSETS
from rules_engine.season_adapter import (
    DEFAULT_S26_START_GRID,
    DEFAULT_S26_TOWER_BUFFS,
    DEFAULT_S25_START_GRID,
    DEFAULT_S25_TOWER_BUFFS,
    STEPS_BY_TOWER_LEVEL,
    make_season_engine,
)

TYPE_NAMES = {
    101: "屏障", 201: "普通战斗", 202: "首领", 203: "试炼场",
    302: "远征商人", 303: "遗迹石板", 304: "瞭望塔", 305: "传送点",
    306: "远征营地", 901: "历练之地",
}

STRATEGIC_BUFF_CHOICES = ("迅疾", "兵粮", "战勋")

_BADGE_LOOKUP: dict[int, str] | None = None
_BUFF_LOOKUP: dict[int, str] | None = None
_BADGE_META: dict[int, dict[str, str]] | None = None
_BUFF_META: dict[int, dict[str, object]] | None = None


def _load_badge_and_buff_tables() -> None:
    global _BADGE_LOOKUP, _BUFF_LOOKUP, _BADGE_META, _BUFF_META
    if _BADGE_LOOKUP is not None and _BUFF_LOOKUP is not None:
        return
    root = Path(__file__).resolve().parent.parent / "canonical"
    badge_map: dict[int, str] = {}
    buff_map: dict[int, str] = {}
    badge_meta: dict[int, dict[str, str]] = {}
    buff_meta: dict[int, dict[str, object]] = {}
    try:
        medals = json.loads((root / "medals.json").read_text(encoding="utf-8"))
        for b in medals.get("badges", []):
            bid = int(b["badge_id"])
            tname = str(b.get("theme_name", ""))
            name = str(b.get("name", ""))
            eff = str(b.get("theme_collection_effect", ""))
            tid_theme = str(b.get("theme_id", ""))
            badge_map[bid] = f"{bid} · {tname}【{name}】（{eff}）"
            badge_meta[bid] = {
                "name": name,
                "theme_id": tid_theme,
                "theme_name": tname,
                "effect": eff,
            }
        for tid_theme, th in medals.get("themes", {}).items():
            for bid in th.get("badge_ids", []):
                bid = int(bid)
                if bid not in badge_map:
                    tname = str(th.get("name", ""))
                    eff = str(th.get("effect", ""))
                    badge_map[bid] = (
                        f"{bid} · {tname}（集齐{th.get('badge_count', 8)}个：{eff}）"
                    )
                    badge_meta[bid] = {
                        "name": str(bid),
                        "theme_id": str(tid_theme),
                        "theme_name": tname,
                        "effect": eff,
                    }
    except Exception:
        pass
    try:
        buffs = json.loads((root / "buffs.json").read_text(encoding="utf-8"))
        for bf in buffs.get("all_buffs", []):
            bf_id = int(bf["id"])
            title = str(bf.get("title", ""))
            desc = str(bf.get("desc", ""))
            rnd = bf.get("round")
            rnd_txt = f"，{rnd}回合" if rnd else "，本赛季有效"
            buff_map[bf_id] = f"{bf_id} · {title}（{desc}{rnd_txt}）"
            buff_meta[bf_id] = {
                "title": title,
                "desc": desc,
                "round": rnd,
            }
    except Exception:
        pass
    _BADGE_LOOKUP = badge_map
    _BUFF_LOOKUP = buff_map
    _BADGE_META = badge_meta
    _BUFF_META = buff_meta


def _get_badge_and_buff_lookup() -> tuple[dict[int, str], dict[int, str]]:
    _load_badge_and_buff_tables()
    return _BADGE_LOOKUP or {}, _BUFF_LOOKUP or {}


def _get_badge_and_buff_meta() -> tuple[dict[int, dict[str, str]], dict[int, dict[str, object]]]:
    _load_badge_and_buff_tables()
    return _BADGE_META or {}, _BUFF_META or {}


BACKGROUND = (18, 20, 26)
LEVELS = (1, 2, 4, 8, 16)


class ArchiveMapData:
    """The source map's real tiles in the attributes read by the existing UI."""

    def __init__(self, archive: ArchiveSeason):
        self.archive = archive
        self.season = {
            "season_id": archive.season_id, "map_id": archive.map_id,
            "begin_time_local": archive.season_window["begin_time_local"],
            "end_time_local": archive.season_window["end_time_local"],
            "duration_days": archive.playable_days["value"],
        }
        reg = {k: archive.map[k] for k in ("x0", "y0", "dx", "dy", "stagger")}
        if (archive.map.get("width"), archive.map.get("height")) == (6820, 5407):
            if (reg.get("x0"), reg.get("y0")) in ((30, 55), (76, 48)):
                reg["x0"] = 29
                reg["y0"] = 18
        self.map = {
            "map_id": archive.map_id,
            "tile_count": len(archive.tiles),
            "image_registration": reg,
        }
        self.tiles: dict[int, Tile] = {}
        for tile in archive.tiles.values():
            name = TYPE_NAMES.get(tile.type, "未知类型")
            detail = archive.tile_detail(tile.tile_id)
            raw = {
                "tile_id": tile.tile_id,
                "type": tile.type,
                "level": tile.level,
                "args": list(tile.args),
                "arg_0_name": detail.get("arg_0_name"),
                "arg_1_name": detail.get("arg_1_name"),
                "config_id_or_destination": detail.get("config_id_or_destination"),
                "reward_pool_id": tile.reward_pool_id,
                "base_reward_pool_exp": detail.get("base_reward_pool_exp"),
                "base_reward_pool_exp_status": detail.get("base_reward_pool_exp_status"),
                "special_reward_name": detail.get("special_reward_name"),
                "guaranteed_drops": detail.get("guaranteed_drops"),
                "is_team0_start_grid_inferred": detail.get("is_team0_start_grid_inferred"),
                "badge_id": tile.badge_id,
                "badge_category": detail.get("badge_category"),
                "badge_effect_claim": detail.get("badge_effect_claim"),
                "buff_id": tile.buff_id,
                "trial_buff_name": detail.get("trial_buff_name"),
                "trial_buff_description": detail.get("trial_buff_description"),
                "trial_buff_catalog_status": detail.get("trial_buff_catalog_status"),
                "show_ornament": tile.ornament,
                "show_ornament_id": detail.get("show_ornament_id"),
                "tower_config_id": detail.get("tower_config_id"),
                "watchtower_combat_debuff_id": detail.get("watchtower_combat_debuff_id"),
                "watchtower_affected_grid_ids": detail.get("watchtower_affected_grid_ids"),
                "affected_by_watchtowers": detail.get("affected_by_watchtowers"),
                "watchtower_strategic_gain_name": detail.get("watchtower_strategic_gain_name"),
                "watchtower_gain_step_count": detail.get("watchtower_gain_step_count"),
                "camp_food_reward_by_stage": detail.get("camp_food_reward_by_stage"),
                "source_status": "ARCHIVED_MAPCONFIG",
                "season_id": archive.season_id,
            }
            self.tiles[tile.tile_id] = Tile(
                tile_id=tile.tile_id, row=tile.row, col=tile.col,
                type=tile.type, type_name_cn=name, type_name_en=name,
                level=tile.level, walkable=tile.walkable, is_barrier=not tile.walkable,
                args=tile.args,
                reward_pool_id=tile.reward_pool_id,
                badge_id=tile.badge_id, buff_id=tile.buff_id,
                normal_neighbors=archive.normal_neighbors(tile.tile_id),
                normal_neighbors_walkable=archive.normal_neighbors(
                    tile.tile_id, walkable_only=True),
                raw=raw,
            )
        self.accessory_tile_ids = frozenset(
            tile.tile_id for tile in archive.tiles.values() if tile.ornament
        )
        self.teleport_map = archive.teleport_map
        self.teleport_by_tile = {
            source: {"source_tile_id": source, "destination_tile_id": dest}
            for source, dest in self.teleport_map.items()
        }
        wt_list = []
        wt_by_tile = {}
        for gid, w in archive.watchtowers_by_tile.items():
            entry = dict(w)
            entry["tile_id"] = int(gid)
            entry["watchtower_id"] = int(w.get("tower_config_id") or w.get("tower_id") or gid)
            entry["affected_tile_ids"] = list(
                w.get("watchtower_affected_grid_ids") or w.get("grid_ids") or []
            )
            wt_list.append(entry)
            wt_by_tile[int(gid)] = entry
        self.watchtowers = {"watchtowers": wt_list}
        self.watchtower_by_tile = wt_by_tile
        self.watchtower_effect_targets = {
            int(k): list(v) for k, v in archive.watchtower_effect_targets.items()
        }
        self.boss_by_tile: dict[int, dict] = {}
        if archive.profile is not None:
            for b in archive.profile.bosses:
                self.boss_by_tile[int(b["grid_id"])] = dict(b)
        self.active_start_grid: int | None = (
            archive.profile.start_grid if archive.profile is not None else None
        )
        self.official_notice = archive.official_notice
        self.rule_overlay = archive.rule_overlay
        self.watchtower_mechanics = archive.watchtower_mechanics
        self.reward_pool_evidence = archive.reward_pool_evidence
        self.reward_pools_verified = archive.reward_pools_verified
        self.start_and_video_rules = archive.start_and_video_rules
        self.source_evidence = archive.source_evidence

    def sync_from_engine_data(
        self,
        engine_data,
        *,
        active_start_grid: int | None = None,
        active_tower_buffs: dict[int, str] | None = None,
    ) -> None:
        """Merge active engine watchtowers, bosses, and dynamic overrides into the UI model."""
        if active_start_grid is not None:
            self.active_start_grid = int(active_start_grid)
        else:
            self.active_start_grid = int(
                engine_data.levels["initial_state_day1"]["team1_start_tile"]
            )
        for gid, b in engine_data.boss_by_tile.items():
            merged_b = dict(self.boss_by_tile.get(int(gid), {}))
            merged_b.update(b)
            self.boss_by_tile[int(gid)] = merged_b

        wt_list = []
        wt_by_tile = {}
        targets: dict[int, list[int]] = {}
        eng_wt_map = {int(w["tile_id"]): w for w in engine_data.watchtowers["watchtowers"]}
        for gid in sorted(set(self.watchtower_by_tile) | set(eng_wt_map)):
            entry = dict(self.watchtower_by_tile.get(gid, {"tile_id": gid}))
            ew = eng_wt_map.get(gid, {})
            if not entry.get("affected_tile_ids") and ew.get("affected_tile_ids"):
                entry["affected_tile_ids"] = list(ew["affected_tile_ids"])
            entry["watchtower_id"] = int(
                entry.get("watchtower_id") or ew.get("watchtower_id") or gid
            )
            gain = (
                (active_tower_buffs or {}).get(gid)
                or ew.get("strategic_gain_name")
                or entry.get("watchtower_strategic_gain_name")
            )
            steps = ew.get("strategic_gain_steps") or entry.get("watchtower_gain_step_count")
            if gain:
                entry["active_strategic_gain_name"] = gain
            if steps is not None:
                entry["active_strategic_gain_steps"] = int(steps)
            for tgt in entry.get("affected_tile_ids") or []:
                targets.setdefault(int(tgt), []).append(gid)
            wt_list.append(entry)
            wt_by_tile[gid] = entry
        self.watchtowers = {"watchtowers": wt_list}
        self.watchtower_by_tile = wt_by_tile
        self.watchtower_effect_targets = targets


class ArchiveBaseMap:
    """Optional published HD map with exact world->level scale; fallback is vector."""

    def __init__(self, archive: ArchiveSeason, on_progress=None):
        self.width = archive.map["width"]
        self.height = archive.map["height"]
        self.reference = find_reference_image(archive)
        self._levels: dict[int, Image.Image] = {}
        self._ratio: dict[int, tuple[float, float]] = {}
        self._image: Image.Image | None = None
        if on_progress:
            on_progress(f"S{archive.season_id} Map{archive.map_id} 地图", 0.5)
        if self.reference is not None:
            try:
                src = Image.open(self.reference).convert("RGBA")
                if src.size != (self.width, self.height):
                    raise ValueError("HD image size differs from source canvas")
                flat = Image.new("RGB", src.size, BACKGROUND)
                flat.paste(src, (0, 0), src)
                from simulator.sprite_repair import repair_archive_basemap
                flat = repair_archive_basemap(flat, archive)
                self._image = flat
                self._levels[1] = flat
                self._ratio[1] = (1.0, 1.0)
            except (OSError, ValueError):
                self.reference = None
                self._image = None

    @property
    def has_image(self) -> bool:
        return self._image is not None

    def _level(self, div: int) -> Image.Image:
        if div not in self._levels:
            lvl = self._image.resize(
                (max(1, self.width // div), max(1, self.height // div)),
                Image.Resampling.LANCZOS)
            self._levels[div] = lvl
            self._ratio[div] = (self.width / lvl.width, self.height / lvl.height)
        return self._levels[div]

    def render(self, cx: float, cy: float, scale: float,
               out_w: int, out_h: int) -> Image.Image:
        canvas = Image.new("RGB", (out_w, out_h), BACKGROUND)
        if not self.has_image:
            return canvas
        world_w = out_w / scale
        world_h = out_h / scale
        left = cx - world_w / 2
        top = cy - world_h / 2

        div = 1
        for d in LEVELS:
            if scale <= 1.0 / d:
                div = d
        lvl = self._level(div)
        lw, lh = lvl.size
        sx, sy = self._ratio[div]
        l = left / sx
        t = top / sy
        r = (left + world_w) / sx
        b = (top + world_h) / sy

        il, it = max(0, math.floor(l)), max(0, math.floor(t))
        ir, ib = min(lw, math.ceil(r)), min(lh, math.ceil(b))
        if ir <= il or ib <= it:
            return canvas
        crop = lvl.crop((il, it, ir, ib))
        eff_x = scale * sx
        eff_y = scale * sy
        new_w = max(1, int(round(crop.width * eff_x)))
        new_h = max(1, int(round(crop.height * eff_y)))
        resample = Image.Resampling.NEAREST if eff_x > 2 else Image.Resampling.BILINEAR
        crop = crop.resize((new_w, new_h), resample)
        px = int(round((il * sx - left) * scale))
        py = int(round((it * sy - top) * scale))
        canvas.paste(crop, (px, py))
        return canvas


class SameSimulatorArchiveApp(App):
    """Full existing App shell and widgets, using the selected season's map."""

    def __init__(
        self,
        season_id: int,
        settings_path=None,
        *,
        start_grid_override: int | None = None,
        tower_buff_override: dict[int, str] | None = None,
    ):
        self.archive = load_archive(season_id)
        self._season_info = self.archive.profile.season_info if self.archive.profile else {}
        self._ornaments = (self.archive.official_notice.get("new_ornament_sets")
                           or self.archive.official_notice.get("reward_ornaments")
                           or self._season_info.get("ornament_sets", []))
        source_data = ArchiveMapData(self.archive)
        self._init_dynamic_defaults(start_grid_override, tower_buff_override)
        super().__init__(
            settings_path=settings_path, data_override=source_data,
            basemap_factory=lambda progress: ArchiveBaseMap(self.archive, progress))
        self.title(f"S{season_id} · Map{self.archive.map_id} 忍界远征 · 模拟器与数据浏览器")
        if season_id in (23, 25, 26):
            self._rebuild_season_engine()
            if season_id == 23:
                self.title(f"S{season_id} · Map{self.archive.map_id} 忍界远征 · 完整模拟器（90天实机已验证）")
            elif season_id == 25:
                self.title(
                    f"S{season_id} · Map{self.archive.map_id} 忍界远征 · "
                    "完整模拟器（3.84.114静态核实 + 动态参数可调）"
                )
            else:
                self.title(
                    f"S{season_id} · Map{self.archive.map_id} 忍界远征 · "
                    "完整模拟器（3.85.92静态核实 + 动态参数可调）"
                )
        self._fill_manual_tab()
        # Acquire the exact published map only when it is not already installed.
        # Never block the Tk event loop.
        if not self.basemap.has_image and season_id in ASSETS:
            import os
            import shutil
            if (shutil.which("gh") or os.environ.get("GH_TOKEN")
                    or os.environ.get("GITHUB_TOKEN")):
                self.after(250, self._install_hd_map)

    def _init_dynamic_defaults(
        self,
        start_grid_override: int | None,
        tower_buff_override: dict[int, str] | None,
    ) -> None:
        sid = self.archive.season_id
        if sid in (25, 26):
            prof_sg = self.archive.profile.start_grid if self.archive.profile is not None else None
            default_start = DEFAULT_S25_START_GRID if sid == 25 else DEFAULT_S26_START_GRID
            default_towers = DEFAULT_S25_TOWER_BUFFS if sid == 25 else DEFAULT_S26_TOWER_BUFFS
            self._default_start_grid = int(prof_sg if prof_sg is not None else default_start)
            default_tb = {int(k): str(v) for k, v in default_towers.items()}
            if self.archive.profile is not None:
                for pw in self.archive.profile.watchtowers:
                    gid = int(pw["grid_id"])
                    if pw.get("strategic_buff"):
                        default_tb[gid] = str(pw["strategic_buff"])
            self._default_tower_buffs = default_tb
        else:
            svr_sg = (self.archive.start_and_video_rules.get("first_team_start_grid") or {}).get("value")
            self._default_start_grid = int(svr_sg or 1039)
            self._default_tower_buffs = {
                int(gid): str(w["watchtower_strategic_gain_name"])
                for gid, w in self.archive.watchtowers_by_tile.items()
                if w.get("watchtower_strategic_gain_name")
            }

        self._active_start_grid = (
            int(start_grid_override) if start_grid_override is not None else self._default_start_grid
        )
        self._start_grid_is_overridden = (
            start_grid_override is not None and int(start_grid_override) != self._default_start_grid
        )
        self._active_tower_buffs = dict(self._default_tower_buffs)
        if tower_buff_override:
            for gid, buff in tower_buff_override.items():
                self._active_tower_buffs[int(gid)] = str(buff)

    @property
    def start_grid_override(self) -> int:
        return self._active_start_grid

    @property
    def tower_buff_override(self) -> dict[int, str]:
        return dict(self._active_tower_buffs)

    def _rebuild_season_engine(self) -> None:
        sid = self.archive.season_id
        sg_arg = (
            self._active_start_grid
            if (sid == 25 or self._start_grid_is_overridden)
            else None
        )
        tb_arg = (
            dict(self._active_tower_buffs)
            if (sid == 25 or self._active_tower_buffs != self._default_tower_buffs)
            else None
        )
        self.engine = make_season_engine(
            sid,
            start_grid_override=sg_arg,
            tower_buff_override=tb_arg,
        )
        self.data.sync_from_engine_data(
            self.engine.data,
            active_start_grid=self._active_start_grid,
            active_tower_buffs=self._active_tower_buffs,
        )
        default_food = self.engine.initial_state().food
        if hasattr(self, "food_var"):
            self.food_var.set(str(default_food))
        if hasattr(self, "sections") and "manual_run" in self.sections:
            for child in self.sections["manual_run"].body.winfo_children():
                if child.winfo_class() == "Label" and "起始粮草" in child.cget("text"):
                    child.configure(text=(f"起始粮草（当前账号实测 {default_food}）" if sid == 26
                                          else f"起始粮草（账号差异，0购买理论口径 {default_food}）"))
        if hasattr(self, "manual_execute_button"):
            self.manual_execute_button.configure(state="normal", text="执行选中动作")
        if hasattr(self, "manual_status"):
            self._set_text_widget(self.manual_status, "尚未开始手动运行", FG)
        files = self._route_files()
        if hasattr(self, "route_var") and self.route_var.get() not in files:
            self.route_var.set(files[0] if files else "")
        if hasattr(self, "route_picker"):
            self.route_picker.configure(values=files)
        if hasattr(self, "route_compare_a"):
            self.route_compare_a.configure(values=files)
            if self.route_compare_a_var.get() not in files:
                self.route_compare_a_var.set(files[0] if files else "")
        if hasattr(self, "route_compare_b"):
            self.route_compare_b.configure(values=files)
            if self.route_compare_b_var.get() not in files:
                self.route_compare_b_var.set(
                    files[1] if len(files) > 1 else (files[0] if files else "")
                )
        self._refresh_dynamic_override_status()
        self._fill_rules_tab()
        self._fill_unknowns_tab()
        self._fill_route_tab()

    def _build_left(self, parent):
        import tkinter as tk
        from tkinter import ttk

        super()._build_left(parent)
        if "search" in self.sections:
            for child in self.sections["search"].body.winfo_children():
                if child.winfo_class() == "Label" and "地块ID" in child.cget("text"):
                    child.configure(
                        text=(
                            "地块ID · 行,列 · 等级N · 起点 · 照射\n"
                            "首领 · 瞭望塔 · 营地 · 传送点 · 徽章\n"
                            f"八卦/晓/木叶 · 饰品{'/'.join(self._ornaments)} · 试炼 · 商人\n"
                            "石板 · 历练 · 屏障 · 普通战斗"
                        )
                    )
                    break

        view = self.sections["view"].body
        self.hd_map_status = tk.Label(
            view, bg=PANEL, fg=MUTED, anchor="w", justify="left",
            wraplength=228, padx=10,
            text=("已加载原始高清地图" if self.basemap.has_image
                  else f"Map {self.archive.map_id} 按地块坐标绘制，暂缺高清底图" if self.archive.season_id not in ASSETS
                  else "尚未安装本赛季高清地图，当前仅显示地块轮廓"))
        self.hd_map_status.pack(fill="x", pady=(6, 1))
        self.hd_map_button = tk.Button(
            view, text="安装 / 载入本赛季高清地图",
            command=self._install_hd_map,
            bg=BG, fg=FG, relief="flat")
        if self.archive.season_id in ASSETS:
            self.hd_map_button.pack(fill="x", padx=10, pady=(1, 6))

        if self.archive.season_id in (25, 26):
            self._build_dynamic_override_panel(parent, tk, ttk)

    def _build_dynamic_override_panel(self, parent, tk, ttk) -> None:
        """Build server-dynamic parameter controls (start_grid and per-tower buffs)."""
        body = self._collapsible(
            parent, "dynamic_params",
            f"S{self.archive.season_id} 服务器动态参数（可覆盖）",
            expanded=True,
        )
        client_version = self.archive.provenance.get("client_version", "客户端")
        tk.Label(
            body,
            text=(
                f"客户端 {client_version} 已核实地图、塔照射与奖励。营地阶段按赛季公告执行。\n"
                "以下两项为服务器动态下发（可调整默认值并重建引擎）："
            ),
            bg=PANEL, fg=MUTED, anchor="w", justify="left", wraplength=228,
            font=("Microsoft YaHei", 8), padx=10,
        ).pack(fill="x", pady=(0, 4))

        tk.Label(
            body,
            text=f"小队 0 出生点（默认 {self._default_start_grid}）",
            bg=PANEL, fg=FG, anchor="w", font=("Microsoft YaHei", 8), padx=10,
        ).pack(fill="x")
        self.start_grid_var = tk.StringVar(value=str(self._active_start_grid))
        sg_candidates = [str(self._default_start_grid)]
        for tid in sorted(self.data.tiles):
            t = self.data.tiles[tid]
            if t.walkable and t.level == 1 and t.row >= 53 and str(tid) not in sg_candidates:
                sg_candidates.append(str(tid))
        self.start_grid_picker = ttk.Combobox(
            body, textvariable=self.start_grid_var, values=sg_candidates[:25],
        )
        self.start_grid_picker.pack(fill="x", padx=10, pady=(1, 4))
        self.start_grid_picker.bind("<Return>", lambda _e: self._on_apply_dynamic_overrides())

        tk.Label(
            body,
            text=("6 座瞭望塔战略增益（逐塔实测）" if self.archive.season_id == 26
                  else "6 座瞭望塔战略增益（动态默认按 Lv1/2/3）"),
            bg=PANEL, fg=FG, anchor="w", font=("Microsoft YaHei", 8), padx=10,
        ).pack(fill="x", pady=(2, 2))
        self.tower_buff_vars: dict[int, tk.StringVar] = {}
        self.tower_buff_pickers: dict[int, ttk.Combobox] = {}
        ordered_towers = sorted(
            self.data.watchtower_by_tile.items(),
            key=lambda item: (int(item[1].get("watchtower_id") or item[0]), item[0]),
        )
        for gid, wt in ordered_towers:
            t = self.data.tiles[gid]
            cfg_id = wt.get("watchtower_id") or gid
            cur_val = self._active_tower_buffs.get(gid, {1: "迅疾", 2: "兵粮", 3: "战勋"}.get(t.level or 1, "迅疾"))
            row = tk.Frame(body, bg=PANEL)
            row.pack(fill="x", padx=10, pady=1)
            tk.Label(
                row,
                text=f"塔{cfg_id}@{gid}(Lv{t.level})",
                bg=PANEL, fg=MUTED, anchor="w", width=15, font=("Consolas", 8),
            ).pack(side="left")
            var = tk.StringVar(value=cur_val)
            cb = ttk.Combobox(
                row, textvariable=var, state="readonly",
                values=STRATEGIC_BUFF_CHOICES, width=6,
            )
            cb.pack(side="right")
            self.tower_buff_vars[gid] = var
            self.tower_buff_pickers[gid] = cb

        btn_row = tk.Frame(body, bg=PANEL)
        btn_row.pack(fill="x", padx=10, pady=(5, 2))
        self.apply_dynamic_button = tk.Button(
            btn_row, text="应用动态参数", command=self._on_apply_dynamic_overrides,
            bg=BG, fg=ACCENT, relief="flat", font=("Microsoft YaHei", 9, "bold"),
            activebackground=ACCENT,
        )
        self.apply_dynamic_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.reset_dynamic_button = tk.Button(
            btn_row, text="恢复默认", command=self._on_reset_dynamic_overrides,
            bg=BG, fg=FG, relief="flat", font=("Microsoft YaHei", 9),
            activebackground=ACCENT,
        )
        self.reset_dynamic_button.pack(side="right", padx=(2, 0))

        self.dynamic_override_status = tk.Label(
            body, text="", bg=PANEL, fg=MUTED, anchor="w", justify="left",
            wraplength=228, font=("Consolas", 8), padx=10,
        )
        self.dynamic_override_status.pack(fill="x", pady=(2, 4))
        self._refresh_dynamic_override_status()

    def _refresh_dynamic_override_status(self) -> None:
        lbl = getattr(self, "dynamic_override_status", None)
        if lbl is None:
            return
        sg_tag = "已覆盖" if self._active_start_grid != self._default_start_grid else "服务器动态默认"
        tb_diff = sum(
            1 for gid, v in self._active_tower_buffs.items()
            if self._default_tower_buffs.get(gid) != v
        )
        tb_tag = f"已覆盖{tb_diff}座" if tb_diff else ("逐塔实测" if self.archive.season_id == 26 else "默认Lv映射")
        lbl.config(
            text=f"当前: 出生点 {self._active_start_grid} [{sg_tag}] | 塔增益 [{tb_tag}]",
            fg=ACCENT if (self._active_start_grid != self._default_start_grid or tb_diff) else MUTED,
        )

    def apply_season_overrides(
        self,
        *,
        start_grid_override: int | None = None,
        tower_buff_override: dict[int, str] | None = None,
    ) -> None:
        """Validate and apply start_grid / per-tower strategic buff overrides and rebuild the engine."""
        if start_grid_override is not None:
            sg = int(start_grid_override)
            if hasattr(self, "start_grid_var"):
                self.start_grid_var.set(str(sg))
        elif hasattr(self, "start_grid_var"):
            sg = int(self.start_grid_var.get().strip())
        else:
            sg = self._active_start_grid

        tile = self.data.tiles.get(sg)
        if tile is None or not tile.walkable:
            raise ValueError(f"无效的小队 0 出生点：{sg}（必须是本赛季可通行地块）")

        tb = dict(self._active_tower_buffs)
        if hasattr(self, "tower_buff_vars"):
            for gid, var in self.tower_buff_vars.items():
                tb[int(gid)] = var.get().strip()
        if tower_buff_override is not None:
            for gid, buff in tower_buff_override.items():
                gid_i = int(gid)
                tb[gid_i] = str(buff).strip()
                if hasattr(self, "tower_buff_vars") and gid_i in self.tower_buff_vars:
                    self.tower_buff_vars[gid_i].set(str(buff).strip())

        for gid, buff in tb.items():
            if gid not in self.data.watchtower_by_tile:
                raise ValueError(f"地块 {gid} 不是本赛季瞭望塔")
            if buff not in STRATEGIC_BUFF_CHOICES:
                raise ValueError(f"不支持的瞭望塔战略增益：{buff}（仅支持 迅疾 / 兵粮 / 战勋）")

        self._active_start_grid = sg
        self._start_grid_is_overridden = (sg != self._default_start_grid)
        self._active_tower_buffs = tb

        if self.session is not None:
            self.session = None
            self.pending_offers = []
        self._rebuild_season_engine()
        if self.mode.get() == "求解路线" and self.route is not None:
            self._route_load()
        if self.selected:
            self._fill_tile_tab(self.selected)
            self._fill_entity_tab(self.selected)
        self._fill_manual_tab()
        self._refresh_rails()
        self._refresh_left_scrollregion()
        self._schedule_redraw()

    def _on_apply_dynamic_overrides(self) -> None:
        from tkinter import messagebox
        try:
            self.apply_season_overrides()
        except ValueError as exc:
            if hasattr(self, "dynamic_override_status"):
                self.dynamic_override_status.config(text=f"参数无效：{exc}", fg=WARN)
            else:
                messagebox.showwarning("动态参数无效", str(exc))

    def _on_reset_dynamic_overrides(self) -> None:
        self.apply_season_overrides(
            start_grid_override=self._default_start_grid,
            tower_buff_override=dict(self._default_tower_buffs),
        )

    def _install_hd_map(self):
        import queue
        import threading
        from simulator.season_map_assets import install_map
        if self.basemap.has_image:
            self.hd_map_status.config(text="已加载原始高清地图", fg=MUTED)
            return
        if getattr(self, "_hd_install_pending", False):
            return
        self._hd_install_pending = True
        self._hd_install_queue = queue.Queue()
        self.hd_map_button.config(state="disabled")
        self.hd_map_status.config(text="正在从本地或 GitHub 获取并核对高清地图…", fg=MUTED)

        def acquire():
            try:
                installed = install_map(self.archive.season_id, replace=True)
                self._hd_install_queue.put((installed, None))
            except Exception as exc:
                self._hd_install_queue.put((None, str(exc)))

        threading.Thread(target=acquire, daemon=True).start()
        self.after(150, self._check_hd_map_install)

    def _check_hd_map_install(self):
        import queue
        try:
            installed, error = self._hd_install_queue.get_nowait()
        except queue.Empty:
            self.after(150, self._check_hd_map_install)
            return
        self._hd_install_pending = False
        self.hd_map_button.config(state="normal")
        if error:
            self.hd_map_status.config(
                text=f"未能自动取得高清图：{error[:160]}",
                fg=WARN)
            return
        self.basemap = ArchiveBaseMap(self.archive)
        if self.basemap.has_image:
            self.hd_map_status.config(
                text=f"高清图已校验并加载：{installed.name}", fg=MUTED)
            self._schedule_redraw()
        else:
            self.hd_map_status.config(
                text="图片已获取，但未能加载；请检查 PNG 文件。", fg=WARN)

    def destroy(self):
        import tkinter as tk
        try:
            for after_id in self.tk.call("after", "info"):
                self.after_cancel(after_id)
        except tk.TclError:
            pass
        super().destroy()

    def _build_sim_panel(self, parent):
        super()._build_sim_panel(parent)
        self.food_var.set("")
        body = self.sections["manual_run"].body
        for child in body.winfo_children():
            if child.winfo_class() == "Label" and "起始粮草" in child.cget("text"):
                child.configure(text="起始粮草：UNKNOWN（本赛季尚无可靠初始值）")
        self.manual_execute_button.configure(
            state="disabled", text="挑战 / 结算待本赛季规则验证")
        self._set_text_widget(self.manual_status,
            f"S{self.archive.season_id} 地图浏览与 season_data 规则层已加载。\n"
            "完整界面保留；占领、战斗、动态 EXP 尚缺少服务器账本验证，无法直接套用 S24 结算。", WARN)

    def _manual_start(self):
        if self.engine is not None:
            return super()._manual_start()
        self._blocked()

    def _manual_load(self):
        if self.engine is not None:
            return super()._manual_load()
        self._blocked()

    def _route_load(self):
        if self.engine is not None:
            return super()._route_load()
        self._blocked()

    def _route_files(self):
        if self.engine is not None:
            return super()._route_files()
        return []

    def _saved_run_rows(self):
        if self.engine is not None:
            return super()._saved_run_rows()
        return []

    def _blocked(self):
        from tkinter import messagebox
        messagebox.showwarning(
            "本赛季结算未验证",
            f"S{self.archive.season_id} 地图与 season_data 证据层已载入原模拟器界面。\n"
            "但战斗 Food、动态结算 EXP、周任务等仍有 UNKNOWN；不能套用 S24 的规则。"
        )

    def _draw_overlays(self):
        if not self.basemap.has_image:
            c = self.canvas
            for tid in self._visible_tiles():
                tile = self.data.tiles[tid]
                colour = "#3c414c" if tile.type == 101 else "#556782"
                c.create_polygon(self.hex_screen(tid, 0.96), fill=colour,
                                 outline="#282d39", width=1)
        super()._draw_overlays()

        start_tid = self._active_start_grid
        if start_tid in self.data.tiles:
            c = self.canvas
            shown = self.display_state
            c.create_polygon(
                self.hex_screen(start_tid, 0.92),
                outline="#ffd166", fill="", width=3 if shown is None else 2,
                dash=() if shown is None else (5, 3),
            )
            team_on_start = any(
                tm.unlocked and tm.tile_id == start_tid
                for tm in (shown.teams if shown else ())
            )
            if not team_on_start:
                x, y = self.centre_screen(start_tid)
                cell_h = self.lat.half_height * 2 * self.scale
                r = max(7.0, min(cell_h * 0.28, 22.0))
                c.create_oval(x - r, y - r, x + r, y + r, fill="#12141a", outline="#ffd166", width=2)
                c.create_text(
                    x, y,
                    text="起点" if cell_h > 22 else "S",
                    fill="#ffd166",
                    font=("Microsoft YaHei", max(7, min(11, int(r * 0.95))), "bold"),
                )

    def _on_hover(self, e):
        tid = self.tile_at(e.x, e.y)
        if tid is None:
            return
        t = self.data.tiles[tid]
        detail = self.archive.tile_detail(tid)
        badge_meta, buff_meta = _get_badge_and_buff_meta()
        lvl = f"{t.level}级 " if t.level else ""
        bits = [f"悬停 {tid} ({t.row},{t.col}) {lvl}{t.type_name_cn}"]

        if tid == self._active_start_grid:
            tag = "服务器动态" if self.archive.season_id in (25, 26) else "录像定位"
            bits.append(f"★小队0出生点[{tag}]")
        if t.type == 304:
            wt = self._effective_watchtower_info(tid)
            gids = wt.get("affected_tile_ids") or []
            gain = wt.get("active_strategic_gain_name")
            steps = wt.get("active_strategic_gain_steps")
            gain_txt = f"{gain}{steps}步" if gain and steps else (gain or "动态未定")
            bits.append(f"塔{wt.get('watchtower_id')} 照射{len(gids)}格(-50%) 增益:{gain_txt}")
        elif tid in self.data.watchtower_effect_targets:
            tids_str = ",".join(map(str, self.data.watchtower_effect_targets[tid]))
            bits.append(f"受塔[{tids_str}]照射(-50%)")
        if t.type == 202:
            binfo = self._effective_boss_info(tid)
            tier = binfo.get("tier") or detail.get("special_reward_name") or f"Lv{t.level}"
            exp = binfo.get("rank_exp")
            drop = "+卷轴" if binfo.get("grants_teleport_scroll") else ""
            exp_txt = f"{exp}EXP" if exp is not None else "EXP?"
            bits.append(f"{tier} {exp_txt}{drop}")
        if t.badge_id:
            bm = badge_meta.get(int(t.badge_id), {})
            bits.append(f"徽章:{bm.get('theme_name', '')}【{bm.get('name', t.badge_id)}】")
        if t.type == 306:
            bits.append("5阶段300/250/200/150/100粮 +1行动")
        if t.teleport_destination is not None:
            bits.append(f"->{t.teleport_destination}")
        if t.type == 203 and t.buff_id:
            bf = buff_meta.get(int(t.buff_id), {})
            title = bf.get("title") or detail.get("trial_buff_name") or str(t.buff_id)
            bits.append(f"试炼:【{title}】{bf.get('desc') or detail.get('trial_buff_description') or ''}")
        if t.type == 901:
            bits.append("首次满分520EXP 0粮/0行动")
        if t.type == 302:
            bits.append("1000积分->30EXP")
        if t.type == 303 and t.args:
            bits.append(f"题库{t.args[0]}")
        if tid in self.accessory_tiles:
            orn_name = detail.get("special_reward_name") or detail.get("show_ornament_id") or "饰品"
            bits.append(f"饰品【{orn_name}】")
        base_exp = detail.get("base_reward_pool_exp")
        if base_exp is not None and t.type not in (202, 302):
            bits.append(f"基础{base_exp}EXP")
        bits.append("可通行" if t.walkable else "不可通行")
        self.status.config(text="  |  ".join(bits))

    def _do_search(self):
        q = self.search_var.get().strip().lower()
        if not q:
            return
        badge_meta, buff_meta = _get_badge_and_buff_meta()
        hits: set[int] = set()
        if q in ("起点", "出生点", "start", "spawn"):
            if self._active_start_grid in self.data.tiles:
                hits = {self._active_start_grid}
        elif q in ("饰品", "ornament", "accessory"):
            hits = set(self.accessory_tiles)
        elif q in ("照射", "受照射", "tower_range", "illuminated"):
            hits = set(self.data.watchtower_effect_targets.keys())
        elif q in ("八卦", "bagua"):
            hits = {tid for tid, t in self.data.tiles.items() if t.badge_id and 20610001 <= t.badge_id <= 20610008}
        elif q in ("晓", "akatsuki"):
            hits = {tid for tid, t in self.data.tiles.items() if t.badge_id and 20610201 <= t.badge_id <= 20610204}
        elif q in ("木叶", "konoha"):
            hits = {tid for tid, t in self.data.tiles.items() if t.badge_id and 20610101 <= t.badge_id <= 20610103}
        elif q in ("卷轴", "scroll", "boss3"):
            hits = {tid for tid, t in self.data.tiles.items() if t.type == 202 and t.level == 6}
        elif q == "boss1":
            hits = {tid for tid, t in self.data.tiles.items() if t.type == 202 and t.level == 3}
        elif q == "boss2":
            hits = {tid for tid, t in self.data.tiles.items() if t.type == 202 and t.level == 5}
        elif q in STRATEGIC_BUFF_CHOICES:
            hits = {
                gid for gid in self.data.watchtower_by_tile
                if self._active_tower_buffs.get(gid) == q
            }
        else:
            for tid in self.accessory_tiles:
                det = self.archive.tile_detail(tid)
                rname = str(det.get("special_reward_name") or "").lower()
                if rname and q in rname:
                    hits.add(tid)
            if not hits:
                for tid, t in self.data.tiles.items():
                    if t.badge_id:
                        bm = badge_meta.get(int(t.badge_id), {})
                        if q in str(bm.get("name", "")).lower():
                            hits.add(tid)
                    if t.type == 203 and t.buff_id:
                        bf = buff_meta.get(int(t.buff_id), {})
                        det = self.archive.tile_detail(tid)
                        if (
                            q in str(bf.get("title", "")).lower()
                            or q in str(bf.get("desc", "")).lower()
                            or q in str(det.get("trial_buff_name", "")).lower()
                        ):
                            hits.add(tid)
        if hits:
            self.search_hits = hits
            self.search_info.config(text=f"命中 {len(hits)} 格")
            if len(hits) == 1:
                self.focus_tile(next(iter(hits)))
            else:
                xs = [self.lat.centre(t)[0] for t in hits]
                ys = [self.lat.centre(t)[1] for t in hits]
                self.cx, self.cy = sum(xs) / len(xs), sum(ys) / len(ys)
            self._schedule_redraw()
            return
        super()._do_search()

    def _effective_watchtower_info(self, tid: int) -> dict:
        wt = dict(self.archive.watchtower_info(tid) or {})
        d_wt = self.data.watchtower_by_tile.get(int(tid), {})
        for k, v in d_wt.items():
            if k not in wt or wt[k] in (None, [], {}):
                wt[k] = v
        wt["affected_tile_ids"] = list(
            d_wt.get("affected_tile_ids") or wt.get("watchtower_affected_grid_ids") or []
        )
        wt["watchtower_id"] = d_wt.get("watchtower_id") or wt.get("tower_config_id") or tid
        active_gain = self._active_tower_buffs.get(int(tid)) or wt.get("watchtower_strategic_gain_name")
        lvl = self.data.tiles[int(tid)].level or 1
        active_steps = (
            d_wt.get("active_strategic_gain_steps")
            or wt.get("watchtower_gain_step_count")
            or STEPS_BY_TOWER_LEVEL.get(lvl)
        )
        wt["active_strategic_gain_name"] = active_gain
        wt["active_strategic_gain_steps"] = active_steps
        return wt

    def _effective_boss_info(self, tid: int) -> dict:
        detail = self.archive.tile_detail(tid)
        binfo = dict(self.data.boss_by_tile.get(int(tid), {}))
        t = self.data.tiles[int(tid)]
        if "tier" not in binfo:
            binfo["tier"] = detail.get("special_reward_name") or {3: "BOSS1", 5: "BOSS2", 6: "BOSS3"}.get(t.level, f"Lv{t.level}")
        if binfo.get("rank_exp") is None:
            binfo["rank_exp"] = detail.get("base_reward_pool_exp") or {3: 300, 5: 500, 6: 1000}.get(t.level)
        if "grants_teleport_scroll" not in binfo:
            drops = detail.get("guaranteed_drops") or []
            binfo["grants_teleport_scroll"] = (t.level == 6) or any(int(d.get("item_id", 0)) == 20600008 for d in drops)
        return binfo

    def _fill_tile_tab(self, tid: int):
        tile = self.data.tiles[tid]
        archive = self.archive
        detail = archive.tile_detail(tid)
        badge_lookup, buff_lookup = _get_badge_and_buff_lookup()
        is_dynamic_season = (archive.season_id in (25, 26))

        orn_id = detail.get("show_ornament_id")
        rew_name = detail.get("special_reward_name")
        if tid in self.data.accessory_tile_ids:
            if rew_name and orn_id:
                orn_str = f"是 · 【{rew_name}】（Item ID {orn_id}，Pool {tile.reward_pool_id}）"
            elif orn_id:
                orn_str = f"是 · 饰品 ID {orn_id}"
            else:
                orn_str = "是"
        else:
            orn_str = "否"

        base_exp = detail.get("base_reward_pool_exp")
        if base_exp is None and tile.type == 202:
            base_exp = self._effective_boss_info(tid).get("rank_exp")
        if base_exp is None and self.engine is not None:
            base_exp = self.engine.base_tile_exp(tile)
        if base_exp is not None:
            src_note = "RewardPoolConfig 核实" if detail.get("base_reward_pool_exp") is not None else "静态配置核实"
            base_exp_str = f"{base_exp} 远征令状经验（{src_note}，非最终动态战勋加成）"
        else:
            base_exp_str = "无固定奖励池 EXP（障碍 / 传送 / 营地 / 历练）"

        arg_desc = f"{list(tile.args)}"
        if detail.get("arg_0_name") and detail.get("arg_0_name") not in ("无", "none", "unused"):
            arg_desc += f" ({detail.get('arg_0_name')}: {tile.args[0] if tile.args else None}"
            if detail.get("arg_1_name") and detail.get("arg_1_name") not in ("无", "none", "unused") and len(tile.args) > 1:
                arg_desc += f", {detail.get('arg_1_name')}: {tile.args[1]}"
            arg_desc += ")"

        boss_extra = ""
        if tile.type == 202:
            binfo = self._effective_boss_info(tid)
            boss_extra = f"（{binfo.get('tier', '')}）"
        rows = [
            ("地块 ID", tid),
            ("游戏坐标", f"第 {tile.row} 行 第 {tile.col} 列"),
            ("地图 / 赛季", f"Map {archive.map_id} / S{archive.season_id}"),
            ("类型", f"{tile.type} · {tile.type_name_cn}" + (boss_extra if tile.type == 202 else (f"（{rew_name}）" if rew_name else ""))),
            ("等级", tile.level if tile.level is not None else "不适用（屏障）"),
            ("可通行", "是" if tile.walkable else "否"),
            ("参数", arg_desc),
            ("相邻地块", ", ".join(map(str, tile.normal_neighbors)) or "－"),
            ("可通行相邻", ", ".join(map(str, tile.normal_neighbors_walkable)) or "－"),
            ("奖励池 ID", tile.reward_pool_id if tile.reward_pool_id is not None else "UNKNOWN"),
            ("静态池基础 EXP", base_exp_str),
            ("徽章信息", badge_lookup.get(tile.badge_id, str(tile.badge_id)) if tile.badge_id is not None else "无"),
            ("试炼 Buff", buff_lookup.get(tile.buff_id, str(tile.buff_id)) if tile.buff_id is not None else "无"),
            ("饰品地块", orn_str),
        ]
        if archive.season_id == 23 and detail.get("is_team0_start_grid_inferred"):
            rows.append(("小队 0 出生点", f"是 · S23 录像高置信地标定位（Day1 路线: {detail.get('first_day_route')}）"))
        elif tid == self._active_start_grid:
            sg_status = "已覆盖" if self._active_start_grid != self._default_start_grid else f"服务器动态默认 {self._default_start_grid}"
            rows.append(("小队 0 出生点", f"是 · S{archive.season_id} [{sg_status}]（可在左侧动态参数面板修改）"))

        drops = detail.get("guaranteed_drops")
        if drops:
            drops_str = " + ".join(f"{d['item_name']}×{d['quantity']}" for d in drops)
            rows.append(("奖励池保底掉落", drops_str))
        elif tile.type == 202 and self._effective_boss_info(tid).get("grants_teleport_scroll"):
            rows.append(("奖励池保底掉落", "时空传送卷轴 (20600008)×1"))

        affected_by = self.data.watchtower_effect_targets.get(tid) or detail.get("affected_by_watchtowers")
        if affected_by:
            rows.append(("受瞭望塔削弱", f"是 · 来自瞭望塔 {', '.join(map(str, affected_by))}（Buff 21 敌方体/忍/防/抗 -50%）"))
        if tile.teleport_destination is not None:
            dest_t = self.data.tiles.get(tile.teleport_destination)
            dest_coord = f"（第 {dest_t.row} 行 第 {dest_t.col} 列）" if dest_t else ""
            rows.append(("固定传送目标", f"{tile.teleport_destination}{dest_coord}"))
        if tile.type == 304:
            wt = self._effective_watchtower_info(tid)
            gain_name = wt.get("active_strategic_gain_name")
            gain_steps = wt.get("active_strategic_gain_steps")
            grid_ids = wt.get("affected_tile_ids") or []
            rows.append(("瞭望塔配置 ID", wt.get("watchtower_id") or (tile.args[0] if tile.args else "UNKNOWN")))
            rows.append(("瞭望塔战斗减益", "Buff 21 · 受塔影响敌方基础体/忍/防/抗 -50%（客户端静态核实）"))
            if gain_name:
                if is_dynamic_season:
                    src_lbl = "已覆盖" if self._default_tower_buffs.get(tid) != gain_name else "服务器动态默认"
                    rows.append(("占领战略增益", f"{gain_name} · {gain_steps} 步 [{src_lbl}，可在左侧调整]"))
                else:
                    extra_note = "，S23 录像核实挑战耗粮 -40%" if gain_name == "兵粮" else ""
                    rows.append(("占领战略增益", f"{gain_name} · {gain_steps} 次有效占领（S23 攻略+等级交叉支持{extra_note}）"))
            else:
                rows.append(("占领战略增益", "UNKNOWN · 需本赛季服务器动态验证"))
            if grid_ids:
                rows.append(("照射坐标集", f"已核实 ({len(grid_ids)} 格): {', '.join(map(str, grid_ids))}"))
            else:
                rows.append(("照射坐标集", "UNKNOWN · 需解包 NinkaiEnseiTowerConfig"))
        if tile.type == 306:
            stages = archive.camp_food_stages()
            if stages:
                stage_str = " / ".join(f"阶段{s['stage']}:{s['camp_food']}" for s in stages)
            else:
                camp_stages = detail.get("camp_food_reward_by_stage") or {"1": 300, "2": 250, "3": 200, "4": 150, "5": 100}
                stage_str = " / ".join(f"阶段{k}:{v}" for k, v in sorted(camp_stages.items(), key=lambda x: int(x[0])))
            rows.append(("营地分阶段产粮", f"{stage_str} 粮草（官方公告+奖池核实）"))

        move = archive.rule("unoccupied_move_food")
        path_move = archive.rule("owned_path_food_per_step")
        bagua = archive.rule("bagua_food_reduction_percent")
        challenge = archive.rule("ordinary_battle_food_by_level")
        if move.resolved:
            move_str = f"未占领 {move.value} / 己方路径 {path_move.value} / 八卦减免 {bagua.value}%（客户端静态配置）"
        elif archive.season_id == 23 and archive.start_and_video_rules:
            move_str = "未占领 50 / 己方路径 10 / 八卦减免 20%（S23 录像 135 次移动核实）"
        else:
            move_str = "UNKNOWN"

        if challenge.resolved:
            chal_str = str(challenge.value)
        elif archive.season_id == 26:
            chal_str = "Lv1~6 每次 100/110/120/130/140/150（沿用 S25）"
        elif archive.season_id == 23 and archive.start_and_video_rules:
            chal_str = "Lv1~3=100/110/120, Lv5=140 录像核实；Lv4=130, Lv6=150 线性模型"
        else:
            chal_str = "Lv1~6: 100/110/120/130/140/150（引擎候选模型；服务器动态结算）"

        rows += [
            ("移动 Food", move_str),
            ("战斗 Food", chal_str),
            ("首次结算 EXP", f"静态保底 {base_exp} EXP（含战勋加成之实际结算见模拟动作预览）" if base_exp is not None else "－"),
        ]
        chunks: list = [(f"S{archive.season_id} · 地块 {tid}\n", "h")]
        if self.session is not None:
            chunks.append(("\n手动模拟 · 当前可执行动作\n", "h"))
            chunks.extend(self._manual_tile_chunks(tid))
            chunks.append(("\n地块参考数据\n", "h"))
        elif self.sim_state:
            chunks.append(("\n本次行动预览（当前模拟状态）\n", "h"))
            chunks.extend(self._preview_chunks(tid))
            chunks.append(("\n地块参考数据\n", "h"))
        for k, value in rows:
            chunks.extend(((f"{k:<16s}", "k"),
                           (f"{value}\n", "warn" if "UNKNOWN" in str(value) else None)))
        self._write_tab("tile", *chunks)

    def _fill_entity_tab(self, tid: int):
        tile = self.data.tiles[tid]
        archive = self.archive
        detail = archive.tile_detail(tid)
        badge_lookup, buff_lookup = _get_badge_and_buff_lookup()
        badge_meta, buff_meta = _get_badge_and_buff_meta()
        rew_name = detail.get("special_reward_name")
        is_dynamic_season = (archive.season_id in (25, 26))
        lines: list = [
            (f"{tile.type_name_cn}" + (f"【{rew_name}】" if rew_name else "") + f" · S{archive.season_id}\n", "h"),
            (f"地块 ID：{tid}（第 {tile.row} 行 第 {tile.col} 列，Lv.{tile.level}）\n", None),
            (f"Config Args：{list(tile.args)}（{detail.get('arg_0_name', 'arg0')} / {detail.get('arg_1_name', 'arg1')}）\n", None),
        ]

        if tid == self._active_start_grid:
            if archive.season_id == 23 and detail.get("is_team0_start_grid_inferred"):
                lines.append((
                    f"\n小队 0 初始出生点（S23 录像高置信地标定位）：Day1 路线 {detail.get('first_day_route')}\n",
                    None,
                ))
            else:
                sg_tag = "已覆盖" if self._active_start_grid != self._default_start_grid else "服务器动态默认"
                lines.append((
                    f"\n★ 小队 0 初始出生点（S{archive.season_id} {sg_tag}：地块 {tid}，可在左侧动态参数面板修改）\n",
                    "h",
                ))

        base_exp = detail.get("base_reward_pool_exp")
        if base_exp is None and tile.type == 202:
            base_exp = self._effective_boss_info(tid).get("rank_exp")
        if base_exp is not None:
            lines.append((
                f"奖励池保底令状经验：{base_exp} 远征令状经验（Pool {tile.reward_pool_id}，RewardPoolConfig 核实）\n",
                None,
            ))

        drops = detail.get("guaranteed_drops")
        if drops:
            lines.append(("奖励池完整保底掉落（RewardPoolConfig）：\n", "h"))
            for d in drops:
                lines.append((f"  · {d['item_name']} (ID {d['item_id']}) × {d['quantity']}\n", None))

        if tile.type == 202:
            binfo = self._effective_boss_info(tid)
            lines.append(("\n首领详情\n", "h"))
            lines.append((f"  阶位 / 等级：{binfo.get('tier')}（Lv.{tile.level}），战斗 ID {tile.args[0] if tile.args else '?'}\n", None))
            lines.append((f"  挑战消耗：200 粮草，1 行动次数；基础令状经验 {binfo.get('rank_exp')}\n", None))
            lines.append((f"  时空传送卷轴：{'掉落 +1 (Item 20600008)' if binfo.get('grants_teleport_scroll') else '无'}\n", None))

        if tile.badge_id is not None:
            bm = badge_meta.get(int(tile.badge_id), {})
            lines.append(("\n徽章详情\n", "h"))
            lines.append((f"  徽章：{badge_lookup.get(tile.badge_id, tile.badge_id)}\n", None))
            if bm:
                lines.append((f"  所属系列：{bm.get('theme_name')} · 集齐效果：{bm.get('effect')}\n", None))
            elif detail.get("badge_effect_claim"):
                lines.append((f"  徽章效果声明：{detail['badge_effect_claim']}\n", None))

        if tile.buff_id is not None:
            bf = buff_meta.get(int(tile.buff_id), {})
            lines.append(("\n试炼场详情\n", "h"))
            lines.append((f"  试炼增益：{buff_lookup.get(tile.buff_id, tile.buff_id)}\n", None))
            desc = bf.get("desc") or detail.get("trial_buff_description")
            if desc:
                lines.append((f"  试炼效果：{desc}\n", None))
            rnd = bf.get("round")
            lines.append((f"  持续回合：{'本赛季有效' if not rnd else f'{rnd} 回合'}（每队上限 6 个）\n", None))

        if detail.get("show_ornament_id") or tid in self.accessory_tiles:
            notice_orns = self._ornaments
            orn_title = f"【{rew_name}】 " if rew_name else ""
            lines.append((
                f"\n专属饰品地块：{orn_title}Item ID = {detail.get('show_ornament_id', '未知')}，"
                f"RewardPool = {tile.reward_pool_id}（本季饰品套装：{' / '.join(notice_orns)}）\n",
                None,
            ))

        affected_by = self.data.watchtower_effect_targets.get(tid) or detail.get("affected_by_watchtowers")
        if affected_by:
            lines.append((
                f"\n受瞭望塔照射：瞭望塔 {', '.join(map(str, affected_by))}（静态减益 Buff 21：敌方体/忍/防/抗 -50%）\n",
                None,
            ))

        if tile.type == 304:
            wt = self._effective_watchtower_info(tid)
            grid_ids = wt.get("affected_tile_ids") or []
            lines.append(("\n瞭望塔详情\n", "h"))
            lines.append((
                f"  瞭望塔配置 ID：{wt.get('watchtower_id')}（等级 Lv.{tile.level}）\n",
                None,
            ))
            lines.append(("  静态战斗削弱：Buff ID 21（受塔影响的敌方地块，敌人基础体/忍/防/抗下降 50%，客户端核实）\n", None))
            gain_name = wt.get("active_strategic_gain_name")
            gain_steps = wt.get("active_strategic_gain_steps")
            if gain_name:
                if is_dynamic_season:
                    src_tag = "已覆盖" if self._default_tower_buffs.get(tid) != gain_name else "服务器动态默认"
                    lines.append((
                        f"  占领战略增益：{gain_name}（持续 {gain_steps} 次占领，仅挑战成功小队生效；[{src_tag}，可在左侧调整]）\n",
                        None,
                    ))
                else:
                    lines.append((
                        f"  占领战略增益：{gain_name}（持续 {gain_steps} 次占领，仅挑战成功小队生效；来源：S23 攻略+等级交叉支持）\n",
                        None,
                    ))
                if gain_name == "兵粮":
                    lines.append((
                        "  兵粮减耗说明：挑战耗粮 -40%（移动耗粮不变；与八卦 -20% 加法叠加为 -60%）。\n",
                        None,
                    ))
                elif gain_name == "战勋":
                    pct = 50 if archive.season_id == 23 else 40
                    lines.append((
                        f"  战勋倍率说明：占领地块所得远征令状经验 +{pct}%。\n",
                        None,
                    ))
            else:
                lines.append(("  占领战略增益：UNKNOWN（需服务器动态 WatchtowerResult）\n", "warn"))
            if grid_ids:
                lines.append((
                    f"  照射目标格 (gridIds，共 {len(grid_ids)} 格，NinkaiEnseiTowerConfig 核实)：\n    {', '.join(map(str, grid_ids))}\n",
                    None,
                ))
                excl = wt.get("excluded_special_or_missing")
                if excl:
                    lines.append((f"    范围内排除的障碍/特殊格：{excl}\n", "k"))
            else:
                lines.append(("  照射目标格 (gridIds)：UNKNOWN（需从 Git LFS 资产解包 NinkaiEnseiTowerConfig）\n", "warn"))

        if tile.type == 306:
            stages = archive.camp_food_stages()
            if stages:
                lines.append((f"\nS{archive.season_id} 官方公告/奖池 · 远征营地 5 阶段产粮表：\n", "h"))
                lines.append(("  占领消耗 0 粮 / 0 行动，净 +1 行动次数（可超每日 6 次上限；每座仅一次）\n", None))
                for st in stages:
                    lines.append((
                        f"  阶段 {st.get('stage')}：{st.get('from')} — {st.get('to_exclusive')}  →  +{st.get('camp_food')} 粮草\n",
                        None,
                    ))

        if tile.type == 302:
            lines.append(("\n远征商人详情（金箱子）\n", "h"))
            lines.append(("  交易消耗：1000 征服积分 → +30 远征令状经验（RewardPool 79992190 已核实）\n", None))
            lines.append(("  说明：移动到该格不等于占领；交易成功后占领数 +1 且商人消失。\n", None))

        if tile.type == 303:
            lines.append(("\n遗迹石板详情\n", "h"))
            lines.append((f"  题库 ID：{tile.args[0] if tile.args else '?'}，挑战耗粮 100，静态池基础 EXP {base_exp}\n", None))

        if tile.type == 901:
            pct = 50 if archive.season_id == 23 else 40
            wm_exp = int(round(520 * (100 + pct) / 100))
            lines.append(("\n历练之地详情\n", "h"))
            lines.append(("  消耗：0 粮草，0 行动次数（0 行动时仍可挑战）\n", None))
            lines.append((f"  首次满分：基础 520 远征令状经验（战勋 +{pct}% -> {wm_exp}）；重复挑战不给经验。\n", None))

        if tile.teleport_destination is not None:
            dest_t = self.data.tiles.get(tile.teleport_destination)
            coord = f"（第 {dest_t.row} 行 第 {dest_t.col} 列）" if dest_t else ""
            lines.append((f"\n固定传送点：与 {tile.teleport_destination}{coord} 双向连通\n", None))

        if is_dynamic_season:
            lines.append((
                f"\n地图与奖池来自客户端 {archive.provenance.get('client_version', '')}，营地阶段按赛季公告执行。"
                "出生点与塔战略增益为服务器动态参数，可在左侧面板覆盖。\n",
                "k",
            ))
        else:
            lines.append(("\n证据边界：本赛季未闭环的挑战费用与服务器动态结算不得套用 S24 数值。\n", "warn"))
        self._write_tab("entity", *lines)

    def _fill_evidence_tab(self, tid: int):
        t = self.data.tiles[tid]
        a = self.archive
        detail = a.tile_detail(tid)
        chunks = [
            (f"S{a.season_id} 原始地图与 season_data 证据链\n", "h"),
        ]
        for key, label in (("map", "地图"), ("season", "赛季"), ("rules", "规则"), ("image", "地图图片"),
                           ("client_version", "客户端版本"), ("resource_version", "资源版本"),
                           ("snapshot_date", "采集日期"), ("common_config_bytes_sha256", "配置 SHA256")):
            if key in a.provenance:
                chunks.append((f"{label}：{a.provenance[key]}\n", None))
        if a.tile_details_meta:
            chunks.extend([
                ("\nseason_data/tile_details 元数据\n", "h"),
                (json.dumps(a.tile_details_meta, ensure_ascii=False, indent=2) + "\n", None),
            ])
        if detail:
            chunks.extend([
                (f"\n地块 {tid} 逐格补充详情（season_data/s{a.season_id}/tile_details.json）\n", "h"),
                (json.dumps(detail, ensure_ascii=False, indent=2) + "\n", None),
            ])
        else:
            chunks.extend([
                ("\n原始记录值（没有跨赛季补全）\n", "h"),
                (json.dumps(t.raw, ensure_ascii=False, indent=2) + "\n", None),
            ])
        self._write_tab("evidence", *chunks)

    def _fill_rules_tab(self):
        a = self.archive
        notice = a.official_notice
        overlay = a.rule_overlay
        chunks = [
            (f"S{a.season_id} / Map{a.map_id} 赛季规则与证据补充层\n", "h"),
            (f"地图地块：{len(a.tiles)}\n", None),
            (f"赛季配置时间：{a.season_window['begin_time_local']} — "
             f"{a.season_window['end_time_local']}\n", None),
            (f"可玩天数：{a.playable_days['value']}（{a.playable_days['status']}）\n", None),
        ]
        if notice:
            orn_sets = self._ornaments
            ninja = (notice.get("warrant_rewards") or {}).get("exclusive_ninja") or notice.get("reward_ninja") or self._season_info.get("exclusive_ninja", "未知")
            theme = notice.get("theme") or notice.get("title") or self._season_info.get("theme", f"S{a.season_id}")
            chunks.append((f"赛季主题 / 奖励：{theme} · 专属忍者【{ninja}】 · 饰品【{' / '.join(orn_sets)}】\n", None))

        chunks.append(("\n1. 已核实的规范数值规则（canonical/season_archive）\n", "h"))
        for key, item in a.numeric_rules.items():
            value = item["value"]
            chunks.append((f"{key:<35} {value if value is not None else 'UNKNOWN'}\n",
                           "warn" if value is None else None))
            chunks.append((f"  [{item['status']}]\n", "k"))

        stages = a.camp_food_stages()
        if stages:
            chunks.append(("\n2. 官方公告与奖池核实 · 远征营地 5 阶段产粮规则（15 处营地）\n", "h"))
            for st in stages:
                chunks.append((
                    f"阶段 {st.get('stage')} ({st.get('from')} ~ {st.get('to_exclusive')}): +{st.get('camp_food')} 粮草\n",
                    None,
                ))

        if a.season_id == 23:
            chunks.append(("\n3. S23 瞭望塔精确照射范围与战略增益（NinkaiEnseiTowerConfig 已核实）\n", "h"))
            chunks.append(("· 静态战斗削弱：Buff 21（受影响敌方地块基础体/忍/防/抗 -50%）\n", None))
            for gid, w in sorted(self.data.watchtower_by_tile.items()):
                gids = w.get("affected_tile_ids") or []
                chunks.append((
                    f"  - 塔 {w.get('watchtower_id')} (地块 {gid}, Lv.{self.data.tiles[gid].level}): "
                    f"{w.get('active_strategic_gain_name')} {w.get('active_strategic_gain_steps')} 步 | 照射 {len(gids)} 格 {gids}\n",
                    None,
                ))
            chunks.append(("· 兵粮录像对账：S23 Day4-6 原录像 16 次折后挑战核实为 -40%×8 次（移动耗粮不变）\n", None))
            chunks.append(("· 战勋倍率说明：占领地块所得远征令状经验 +50%\n", None))
        elif a.season_id in (25, 26):
            chunks.append((f"\n3. S{a.season_id} 瞭望塔精确照射范围与服务器动态战略增益配置\n", "h"))
            chunks.append((f"· 静态战斗削弱：Buff 21（受塔影响敌方地块体/忍/防/抗 -50%，客户端 {a.provenance.get('client_version', '客户端')} 核实）\n", None))
            chunks.append(("· 战略增益（服务器动态 WatchtowerResult，当前生效值可在左侧覆盖）：\n", "k"))
            for gid, w in sorted(self.data.watchtower_by_tile.items()):
                gids = w.get("affected_tile_ids") or []
                gain = self._active_tower_buffs.get(gid, w.get("active_strategic_gain_name", "?"))
                steps = w.get("active_strategic_gain_steps", STEPS_BY_TOWER_LEVEL.get(self.data.tiles[gid].level or 1, "?"))
                src_tag = "已覆盖" if self._default_tower_buffs.get(gid) != gain else "服务器动态默认"
                chunks.append((
                    f"  - 塔 {w.get('watchtower_id')} (地块 {gid}, Lv.{self.data.tiles[gid].level}): "
                    f"{gain} {steps} 步 [{src_tag}] | 照射 {len(gids)} 格 {gids}\n",
                    None,
                ))
            chunks.append((
                f"· 小队 0 出生点：{self._active_start_grid} "
                f"[{'已覆盖' if self._active_start_grid != self._default_start_grid else f'服务器动态默认 {self._default_start_grid}'}]\n",
                None,
            ))

        if a.season_id == 23 and a.start_and_video_rules:
            svr = a.start_and_video_rules
            st_g = svr.get("first_team_start_grid", {})
            ov = svr.get("original_video_verified", {})
            chunks.append(("\n4. S23 奖励池全量闭环与原录像对账规则\n", "h"))
            chunks.append(("· 奖励池全量闭环（1,505 格）：普通/试炼/石板 Lv1~6 = 35/40/45/50/55/60 EXP，商人 = 30 EXP，12 个紫藤/冰霜饰品格 = 35 EXP，BOSS1 = 300 EXP，BOSS2 = 500 EXP，BOSS3 = 1000 EXP + 传送卷轴×1\n", None))
            chunks.append((f"· 小队 0 初始出生点：地块 {st_g.get('value')}（Day1 路线 {st_g.get('first_day_route')}）\n", None))
            chunks.append(("· 移动与八卦（135 次移动对账）：未占领 50 粮 / 己方路径 10 粮；集齐 8 八卦后 -20%（40 / 8）\n", None))
            chunks.append(("· 普通战斗耗粮（122 次挑战对账）：Lv1~6 = 100/110/120/130/140/150\n", None))
            chunks.append((f"· 开局粮草：录像可见 3200 / 满配可达 {ov.get('user_confirmed_full_opening_food_obtainable', 6800)}\n", None))
        elif a.season_id in (25, 26):
            tp_pairs = len(self.data.teleport_map) // 2
            bosses = sorted(tid for tid, t in self.data.tiles.items() if t.type == 202)
            trials = sum(1 for t in self.data.tiles.values() if t.type == 203)
            trains = sum(1 for t in self.data.tiles.values() if t.type == 901)
            merchants = sum(1 for t in self.data.tiles.values() if t.type == 302)
            tablets = sum(1 for t in self.data.tiles.values() if t.type == 303)
            chunks.append((f"\n4. S{a.season_id} Map {a.map_id} 实体统计与规则（{a.provenance.get('client_version', '客户端')} 客户端核实 + 引擎配置）\n", "h"))
            chunks.append((f"· 首领（{len(bosses)} 处）：BOSS1 (Lv3)=300 EXP + 八卦徽章，BOSS2 (Lv5)=500 EXP，BOSS3 (Lv6)=1000 EXP + 传送卷轴(20600008)\n", None))
            chunks.append(("· 徽章（15 处）：八卦 8（移动/挑战 -20%）+ 晓 4（首领伤害 +50%）+ 木叶 3（征服积分 +10%）\n", None))
            chunks.append((f"· 固定传送：{tp_pairs} 对 / {len(self.data.teleport_map)} 个端点；试炼场 {trials} 处；历练之地 {trains} 处（首次满分 520 EXP）\n", None))
            chunks.append((f"· 远征商人 {merchants} 处（1000 积分 -> 30 EXP），遗迹石板 {tablets} 处，{'/'.join(self._ornaments)}饰品 {len(self.accessory_tiles)} 处（35 EXP）\n", None))
            source = "沿用 S25，待 S26 服务器结算核对" if a.season_id == 26 else "S25 规则"
            chunks.append((f"· 移动与减耗：未占领 50 / 己方路径 10（八卦后 40 / 8），普通挑战 Lv1~6 = 100/110/120/130/140/150 [{source}]\n", None))

        inh = overlay.get("inherited_candidates_not_direct_s23_proof")
        if isinstance(inh, dict) and inh:
            chunks.append(("\n5. 跨赛季继承候选值（仅供对比）\n", "h"))
            for k, v in inh.items():
                chunks.append((f"{k}: {v.get('value')}  [{v.get('status')}]\n", "k"))

        if self.engine is not None:
            if a.season_id == 23:
                chunks.append(("\n规则引擎：S23 90 天实机录像全闭环引擎已启用，支持完整手动模拟与路线回放。\n", None))
            else:
                chunks.append((
                    f"\n规则引擎：S{a.season_id} 完整模拟器已启用（客户端 {a.provenance.get('client_version', '')} 静态核实 + "
                    f"出生点 {self._active_start_grid} 与瞭望塔动态增益可调），支持手动模拟、S{a.season_id} 路线回放与 A/B 比较。\n",
                    None,
                ))
        else:
            chunks.append(("\n规则引擎：未启用。\n", "warn"))
        self._write_tab("rules", *chunks)

    def _fill_unknowns_tab(self):
        a = self.archive
        overlay = a.rule_overlay
        chunks = [(f"S{a.season_id} 证据边界与服务器动态参数说明\n", "h")]
        if a.season_id in (25, 26) and self.engine is not None:
            chunks.append((
                f"当前引擎动态设定：小队 0 出生点 = {self._active_start_grid}"
                f"（默认 {self._default_start_grid}），瞭望塔战略增益 = {self._active_tower_buffs}\n\n",
                None,
            ))
        for key, item in a.numeric_rules.items():
            if item["value"] is None:
                chunks.extend(((f"{key}：UNKNOWN\n", "warn"),
                               (f"  {item['status']}\n", "k")))
        extra_unresolved = overlay.get("not_resolved") or overlay.get("not_closed") or {}
        if isinstance(extra_unresolved, dict) and extra_unresolved:
            chunks.append(("\nseason_data/rule_evidence_overlay 补充未闭环 / 服务器动态项\n", "h"))
            for k, v in extra_unresolved.items():
                chunks.extend(((f"{k}\n", "warn"), (f"  {v}\n", "k")))
        conflicts = overlay.get("conflicts") or {}
        if isinstance(conflicts, dict) and conflicts:
            chunks.append(("\n已记录的资料来源冲突\n", "h"))
            for k, v in conflicts.items():
                chunks.extend(((f"{k}\n", "warn"), (f"  {v}\n", "k")))
        chunks.append(("\n服务器动态项可在左侧面板显式覆盖，不伪装为客户端静态配置。\n", "k"))
        self._write_tab("unknowns", *chunks)

    def _fill_route_tab(self):
        if self.engine is not None:
            return super()._fill_route_tab()
        self._write_tab("route",
            (f"S{self.archive.season_id} / Map{self.archive.map_id} 求解路线\n", "h"),
            ("本赛季规则引擎未启用。\n", "warn"))

    def _fill_manual_tab(self):
        if self.engine is not None:
            return super()._fill_manual_tab()
        self._write_tab("manual",
            (f"S{self.archive.season_id} · 手动模拟\n", "h"),
            ("本赛季规则引擎未启用。\n", "warn"))
