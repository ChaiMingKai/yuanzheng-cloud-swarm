"""Map canvas rendering, viewport transform, overlays, and pointer interactions."""
from __future__ import annotations

import tkinter as tk
from PIL import ImageTk

from rules_engine.geometry import ViewTransform
from rules_engine.movement import Legality
from simulator.manual import legal_targets
from simulator.theme import (
    ACCENT, BG, FG, MUTED, ROUTE_PATH_COLOUR, ROUTE_TARGET_COLOUR,
    ROUTE_TRAIL_COLOUR, TEAM_COLOURS, TEAM_INK, TYPE_STYLE, WARN,
)


class CanvasMixin:
    """Hex-map canvas rendering and pointer controls mixed into Simulator App."""

    def view(self) -> ViewTransform:
        return ViewTransform(self.cx, self.cy, self.scale,
                             max(1, self.canvas.winfo_width()),
                             max(1, self.canvas.winfo_height()))

    def hex_screen(self, tile_id: int, shrink: float = 1.0) -> list[float]:
        """The one place a tile's on-screen polygon is produced."""
        return self.view().poly_to_screen(self.lat.polygon(tile_id, shrink))

    def centre_screen(self, tile_id: int) -> tuple[float, float]:
        return self.view().to_screen(*self.lat.centre(tile_id))

    def tile_at(self, sx: float, sy: float) -> int | None:
        wx, wy = self.view().to_world(sx, sy)
        return self.lat.tile_at(wx, wy, exists=lambda t: t in self.data.tiles)

    def _schedule_redraw(self) -> None:
        if self._pending:
            return
        self._pending = self.after(16, self.redraw)

    def redraw(self) -> None:
        self._pending = None
        c = self.canvas
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        img = self.basemap.render(self.cx, self.cy, self.scale, w, h)
        self._photo = ImageTk.PhotoImage(img)
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._photo)
        self._draw_overlays()
        self._draw_status()

    def _visible_tiles(self):
        v = self.view()
        x0, y0, x1, y1 = v.visible_world_rect(pad=120)
        for tid in self.data.tiles:
            wx, wy = self.lat.centre(tid)
            if x0 <= wx <= x1 and y0 <= wy <= y1:
                yield tid

    def _draw_overlays(self) -> None:
        c = self.canvas
        L = {k: v.get() for k, v in self.layer_vars.items()}
        v = self.view()
        cell_h = self.lat.half_height * 2 * self.scale
        show_text = cell_h > 22
        shown = self.display_state
        external = getattr(self, "external_route_viewer", None)
        external_active = external is not None and external.active
        occupied = (set() if external_active
                    else shown.occupied_tiles if shown else set())
        legal: dict[int, str] = {}
        if L.get("legal") and self.mode.get() == "手动模拟" and self.session is not None:
            legal = legal_targets(self.session)
        marker_layers = {202: "boss", 304: "tower", 306: "camp", 305: "teleport",
                         203: "trial", 302: "merchant", 303: "tablet", 901: "lilian",
                         101: "barrier"}

        if L["tower_range"]:
            for w in self.data.watchtowers["watchtowers"]:
                for tgt in w["affected_tile_ids"]:
                    if tgt in self.data.tiles:
                        c.create_polygon(self.hex_screen(tgt, 0.90), outline="#41e07a",
                                         fill="", width=1)

        if L["teleport"]:
            for src, dst in self.data.teleport_map.items():
                if src > dst:
                    continue
                x1, y1 = self.centre_screen(src)
                x2, y2 = self.centre_screen(dst)
                c.create_line(x1, y1, x2, y2, fill="#41d5e0", width=2, dash=(6, 4))

        if L["neighbors"] and self.selected:
            sx, sy = self.centre_screen(self.selected)
            for n in self.data.tiles[self.selected].normal_neighbors:
                nx, ny = self.centre_screen(n)
                col = "#ffffff" if self.data.tiles[n].walkable else "#ff6b6b"
                c.create_line(sx, sy, nx, ny, fill=col, width=2)
                c.create_polygon(self.hex_screen(n, 0.80), outline=col, fill="", width=1)

        for tid in self._visible_tiles():
            t = self.data.tiles[tid]
            layer = marker_layers.get(t.type)
            drawn = False
            if layer and L.get(layer):
                colour = TYPE_STYLE.get(t.type, ("#ffffff", ""))[0]
                c.create_polygon(self.hex_screen(tid, 0.72), outline=colour, fill="", width=2)
                drawn = True
            if L["medal"] and t.badge_id:
                c.create_polygon(self.hex_screen(tid, 0.86), outline="#ffe066", fill="", width=2)
                drawn = True
            if L["legal"] and tid in legal:
                # Where the SELECTED team could legally go right now, from the
                # engine's own movement offers. CONDITIONAL is drawn differently
                # because it depends on a rule the evidence has not closed --
                # painting it as plainly legal would be asserting certainty the
                # model does not have.
                colour = "#41e07a" if legal[tid] == "LEGAL" else "#ffd166"
                c.create_polygon(self.hex_screen(tid, 0.62), outline=colour,
                                 fill="", width=2)
                drawn = True
            if L["accessory"] and tid in self.accessory_tiles:
                # 饰品地块: drawn at its own radius and its own colour so it
                # never merges visually with the 徽章 ring above -- they are
                # different rewards on tiles that are otherwise ordinary Lv1
                # battles, and the map is the one place that has to keep them apart.
                c.create_polygon(self.hex_screen(tid, 0.80), outline="#c77dff",
                                 fill="", width=2)
                drawn = True
            if L["other"] and t.type not in marker_layers and t.type != 201:
                c.create_polygon(self.hex_screen(tid, 0.72), outline="#ffffff", fill="", width=1)
                drawn = True
            if L["occupied"] and tid in occupied:
                c.create_polygon(self.hex_screen(tid, 0.96), outline="#7CFF7C", fill="", width=2)
            if tid in self.search_hits:
                c.create_polygon(self.hex_screen(tid, 1.0), outline="#ff6ec7", fill="", width=3)
            if tid in self.highlight:
                c.create_polygon(self.hex_screen(tid, 0.94), outline=ACCENT, fill="", width=3)
            if show_text:
                label = None
                if L["level"] and t.level:
                    label = str(t.level)
                if L["tile_id"]:
                    label = str(tid)
                if L["coords"]:
                    label = f"{t.row},{t.col}"
                if label:
                    x, y = self.centre_screen(tid)
                    size = max(7, min(13, int(cell_h * 0.24)))
                    c.create_text(x, y, text=label, fill="#f5f7ff", font=("Consolas", size))

        if self.mode.get() == "求解路线":
            self._draw_route_overlays()

        if self.selected:
            c.create_polygon(self.hex_screen(self.selected, 1.0), outline="#ffffff",
                             fill="", width=3)

        # Teams are drawn LAST so nothing on the map can cover them: not the
        # occupied wash, not the legal-target rings, not an accessory mark and
        # not the selected-tile outline. External preview draws its own
        # action-trace-only team markers and must not show the unrelated
        # default simulation's starting team positions.
        if shown and not external_active:
            for team in shown.teams:
                if not team.unlocked:
                    continue
                x, y = self.centre_screen(team.tile_id)
                self._draw_team_marker(c, x, y, team.team_id,
                                       team.team_id == shown.current_team_id)

    def _draw_team_marker(self, c, x: float, y: float, team_id: int,
                          selected: bool) -> None:
        """A small pawn, drawn with canvas vectors. Presentation only.

        v21 replaced a flat triangle carrying "T1" text. On brown, yellow and
        green terrain that triangle was genuinely hard to find, which matters a
        lot when the whole job is "where is my team right now".

        What makes it visible is not the colour -- it is the dark disc behind it.
        A silhouette on its own competes with whatever terrain happens to be
        underneath; the same silhouette on a solid dark ground reads at a glance
        against all three biomes. Colour, the number and (for the selected team)
        a ring and a pointer are then layered on top, so the marker is still
        legible in greyscale and to a colourblind reader: the number never goes
        away, and "which team is selected" is answered by shape, not hue.

        No image file: everything here is `create_oval` / `create_polygon`, so
        there is no asset to ship, nothing to load and nothing to scale badly.

        Size is bounded at BOTH ends. Zoomed out it stops shrinking so the team
        can still be found; zoomed in it stops growing so it never swallows the
        tile or the special-tile icon underneath.
        """
        cell = self.lat.half_height * 2 * self.scale
        r = max(8.0, min(cell * 0.34, 30.0))
        body = TEAM_COLOURS[team_id % len(TEAM_COLOURS)]

        c.create_oval(x - r * 1.18, y - r * 1.18, x + r * 1.18, y + r * 1.18,
                      fill="#0b0d12", outline="")
        if selected:
            c.create_oval(x - r * 1.18, y - r * 1.18, x + r * 1.18, y + r * 1.18,
                          outline="#ffffff", width=max(2, int(r * 0.16)))
            # a pointer above the head: a SHAPE cue, so "selected" survives
            # greyscale and colourblindness
            c.create_polygon(x - r * 0.40, y - r * 1.78, x + r * 0.40, y - r * 1.78,
                             x, y - r * 1.28, fill=body, outline="#0b0d12", width=1)

        # The pawn sits in the UPPER part of the disc and the number sits below
        # it, so the two never overlap. Writing the digit across the torso -- the
        # obvious first try -- merged it into the gap between the shoulders and
        # stopped being readable at exactly the sizes that matter.
        #
        # shoulders and torso
        c.create_polygon(x - r * 0.54, y + r * 0.22, x - r * 0.42, y - r * 0.14,
                         x - r * 0.16, y - r * 0.34, x + r * 0.16, y - r * 0.34,
                         x + r * 0.42, y - r * 0.14, x + r * 0.54, y + r * 0.22,
                         fill=body, outline="#0b0d12", width=max(1, int(r * 0.09)),
                         smooth=False)
        # head
        c.create_oval(x - r * 0.30, y - r * 0.94, x + r * 0.30, y - r * 0.36,
                      fill=body, outline="#0b0d12", width=max(1, int(r * 0.09)))

        # The number badge hangs on the lower rim, clear of the torso, and has a
        # FLOOR on its own size: it stops shrinking with the pawn, because a
        # marker whose digit has become an amber smudge has lost the only cue
        # that is neither colour nor shape. Slightly overhanging the disc is
        # deliberate -- it reads as a unit tag rather than a stain on the body.
        br = max(7.0, r * 0.46)
        by = y + r * 0.74
        c.create_oval(x - br, by - br, x + br, by + br,
                      fill=body, outline="#0b0d12", width=max(1, int(br * 0.22)))
        c.create_text(x, by, text=str(team_id + 1),
                      font=("Consolas", max(8, int(br * 1.25)), "bold"), fill=TEAM_INK)

    def _draw_route_overlays(self) -> None:
        """The replay's own marks: where the team is going and how it got here.

        Deliberately sparse. Showing every path segment of every step at once
        makes the map unreadable, so the *current* step's movement path is drawn
        in full and the rest of the route is available as numbered stops behind
        the 显示完整路线 toggle.
        """
        if not self.route or self.player is None:
            return
        c = self.canvas
        step = self.current_route_step()

        if self.show_full_route.get():
            stops = []
            for st in self.route.steps:
                tgt = st.target_tile
                if tgt is None or (stops and stops[-1][0] == tgt):
                    continue
                stops.append((tgt, st.index))
            for (a, _ia), (b, _ib) in zip(stops, stops[1:]):
                x1, y1 = self.centre_screen(a)
                x2, y2 = self.centre_screen(b)
                c.create_line(x1, y1, x2, y2, fill=ROUTE_TRAIL_COLOUR, width=1, dash=(3, 5))
            for order, (tile, _idx) in enumerate(stops, 1):
                x, y = self.centre_screen(tile)
                rr = max(6.0, self.lat.half_height * self.scale * 0.34)
                c.create_oval(x - rr, y - rr, x + rr, y + rr, fill="#1b2030",
                              outline=ROUTE_TRAIL_COLOUR, width=2)
                c.create_text(x, y, text=str(order), fill=ROUTE_TRAIL_COLOUR,
                              font=("Consolas", max(7, int(rr * 0.95))))

        if step is None:
            return
        path = list(step.movement_path)
        if len(path) >= 2:
            pts = []
            for tile in path:
                pts.extend(self.centre_screen(tile))
            c.create_line(*pts, fill=ROUTE_PATH_COLOUR, width=3,
                          arrow="last", arrowshape=(10, 12, 4))
        if step.source_tile:
            c.create_polygon(self.hex_screen(step.source_tile, 0.82),
                             outline=ROUTE_PATH_COLOUR, fill="", width=2)
        if step.target_tile:
            c.create_polygon(self.hex_screen(step.target_tile, 1.0),
                             outline=ROUTE_TARGET_COLOUR, fill="", width=3)
        for tile in step.occupied_added:
            c.create_polygon(self.hex_screen(tile, 0.90), outline="#7CFF7C", fill="", width=3)
        if step.flying_used and step.target_tile:
            x, y = self.centre_screen(step.target_tile)
            rr = max(8.0, self.lat.half_height * self.scale * 0.6)
            c.create_oval(x - rr, y - rr, x + rr, y + rr, outline="#41d5e0", width=2,
                          dash=(4, 3))
        if step.fixed_teleport_used and step.source_tile and step.target_tile:
            x1, y1 = self.centre_screen(step.source_tile)
            x2, y2 = self.centre_screen(step.target_tile)
            c.create_line(x1, y1, x2, y2, fill="#41d5e0", width=3, dash=(8, 4))
        if step.team_unlocked:
            _team_id, spawn = step.team_unlocked
            c.create_polygon(self.hex_screen(spawn, 1.06), outline="#ff6ec7", fill="", width=3)

    def _draw_status(self) -> None:
        parts = [f"缩放 {self.scale:.3f}", f"地块 {len(self.data.tiles)}",
                 f"地图 {self.data.map['map_id']}  赛季 {self.data.season['season_id']}"]
        if self.selected:
            t = self.data.tiles[self.selected]
            parts.append(f"已选 {self.selected} ({t.row},{t.col}) {t.type_name_cn}")
        if self.highlight:
            parts.append(f"高亮：{self.highlight_label}（{len(self.highlight)}）")
        shown = self.display_state
        if shown:
            parts.append(f"第{shown.day}天 {shown.level}级 经验{shown.exp} 粮草{shown.food} "
                         f"已占领{len(shown.occupied_tiles)}")
            if self.session is not None:
                parts.append(f"征服积分{shown.conquest_points} "
                             f"巡逻令旗{shown.daily_patrol_flags}")
        if self.mode.get() == "求解路线" and self.route and self.player:
            parts.append(f"求解路线 {self.route.run_id} {self.player.progress_text()} "
                         f"[{self.route.status}]")
        self.status.config(text="   |   ".join(parts))

    def _on_press(self, e):
        self._drag = (e.x, e.y, self.cx, self.cy, False)

    def _on_drag(self, e):
        if not self._drag:
            return
        x0, y0, cx0, cy0, _ = self._drag
        dx, dy = e.x - x0, e.y - y0
        self._drag = (x0, y0, cx0, cy0, abs(dx) > 3 or abs(dy) > 3)
        self.cx = cx0 - dx / self.scale
        self.cy = cy0 - dy / self.scale
        self._schedule_redraw()

    def _on_release(self, e):
        moved = self._drag[4] if self._drag else False
        self._drag = None
        if not moved:
            tid = self.tile_at(e.x, e.y)
            if tid is not None:
                self.select(tid)

    def _on_wheel(self, e):
        """Map zoom. Returns "break" so the left-column router never sees it.

        Belt and braces: `_wheel_router` also refuses anything outside
        `left_host`, so the map would be safe even without this.
        """
        wx, wy = self.view().to_world(e.x, e.y)
        step = self._wheel_steps(e)
        if not step:
            return "break"
        self._zoom((1 / 1.15) ** step, anchor=(wx, wy, e.x, e.y))
        return "break"

    def _on_hover(self, e):
        tid = self.tile_at(e.x, e.y)
        if tid is None:
            return
        t = self.data.tiles[tid]
        lvl = f"{t.level}级 " if t.level else ""
        self.status.config(text=f"悬停 {tid}  ({t.row},{t.col})  {lvl}{t.type_name_cn}"
                                f"  {'可通行' if t.walkable else '不可通行'}")

    def _zoom(self, factor: float, anchor=None):
        new = max(0.03, min(3.0, self.scale * factor))
        if anchor:
            wx, wy, sx, sy = anchor
            w = self.canvas.winfo_width() or 1
            h = self.canvas.winfo_height() or 1
            self.scale = new
            self.cx = wx - (sx - w / 2) / self.scale
            self.cy = wy - (sy - h / 2) / self.scale
        else:
            self.scale = new
        self._schedule_redraw()

    def _fit(self):
        self.canvas.update_idletasks()
        w = max(1, self.canvas.winfo_width())
        h = max(1, self.canvas.winfo_height())
        self.scale = min(w / self.basemap.width, h / self.basemap.height) * 0.98
        self.cx = self.basemap.width / 2
        self.cy = self.basemap.height / 2
        self._schedule_redraw()

    def _clear_highlight(self):
        self.highlight = set()
        self.search_hits = set()
        self.highlight_label = ""
        self._schedule_redraw()

    def select(self, tile_id: int):
        """A click SELECTS. It never commits anything.

        The manual mode's whole safety story: inspect, choose an action, read
        the preview, then press Execute. A map click that acted immediately
        would make following a video a minefield, and Undo would be repairing
        damage rather than preventing it.
        """
        self.selected = tile_id
        self._fill_tile_tab(tile_id)
        self._fill_entity_tab(tile_id)
        self._fill_evidence_tab(tile_id)
        if self.session is not None:
            self._manual_fill_offers()
        self._refresh_rails()
        self._schedule_redraw()

    def focus_tile(self, tile_id: int):
        self.cx, self.cy = self.lat.centre(tile_id)
        self.select(tile_id)

    def _highlight_from_selection(self):
        if not self.selected:
            return
        t = self.data.tiles[self.selected]
        if t.tile_id in self.data.watchtower_by_tile:
            wt = self.data.watchtower_by_tile[t.tile_id]
            self.highlight = set(wt["affected_tile_ids"])
            self.highlight_label = f"瞭望塔 {wt['watchtower_id']} 影响地块"
        elif t.tile_id in self.data.teleport_by_tile:
            e = self.data.teleport_by_tile[t.tile_id]
            self.highlight = {e["destination_tile_id"]}
            self.highlight_label = f"{t.tile_id} 的传送目标"
        else:
            cover = self.data.watchtower_effect_targets.get(t.tile_id)
            if cover:
                self.highlight = set(cover)
                self.highlight_label = "影响本格的瞭望塔"
            else:
                self.highlight = set(t.normal_neighbors)
                self.highlight_label = "相邻地块"
        self._schedule_redraw()
