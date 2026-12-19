"""Map-agnostic Lv1 (0-Buy) progression physics, smart weekly/patrol timing, and rollover projection.

100% map-agnostic (zero hardcoded tile IDs or season-specific coordinate branches).
Strictly respects sealed `rules_engine` (`allow_gaps=False`) and `POLICY_OPTIMISTIC_100` (5x100 weekly).
"""
from __future__ import annotations

from typing import Any

from rules_engine import Action, ActionKind, POLICY_OPTIMISTIC_100
from solver.core.model import MapModel, SimSession


def extract_level_breakpoints(mm: MapModel) -> dict[str, Any]:
    """Dynamically extract daily-food, patrol, and team-unlock EXP thresholds from canonical levels."""
    unit = int(mm.d.season["exp_per_level"])
    max_lv = int(mm.d.levels["max_configured_level"])
    food_tiers: list[tuple[int, int, int]] = []      # (exp_req, level, daily_food)
    patrol_tiers: list[tuple[int, int, int]] = []    # (exp_req, level, patrol_count)
    unlock_tiers: list[tuple[int, int, int]] = []    # (exp_req, level, team_index)

    prev_food = None
    prev_patrol = None
    for lv in range(1, max_lv + 1):
        row = mm.d.level_row(lv)
        exp_req = (lv - 1) * unit
        df = int(row["daily_food"])
        pg = int(row["patrol_grid_count"])
        if df != prev_food:
            food_tiers.append((exp_req, lv, df))
            prev_food = df
        if pg != prev_patrol:
            patrol_tiers.append((exp_req, lv, pg))
            prev_patrol = pg

    for entry in sorted(mm.d.teams["unlock_levels"], key=lambda r: int(r["unlock_level"])):
        ulv = int(entry["unlock_level"])
        t_idx = int(entry["team_index"])
        if t_idx > 0:
            unlock_tiers.append(((ulv - 1) * unit, ulv, t_idx))

    max_daily_food = food_tiers[-1][2] if food_tiers else 1600
    max_food_exp = food_tiers[-1][0] if food_tiers else 18900
    return {
        "exp_per_level": unit,
        "food_tiers": food_tiers,
        "patrol_tiers": patrol_tiers,
        "unlock_tiers": unlock_tiers,
        "max_daily_food": max_daily_food,
        "max_food_exp": max_food_exp,
    }


def get_lv1_breakpoints(mm: MapModel) -> dict[str, Any]:
    cached = getattr(mm, "_lv1_breakpoints_cache", None)
    if cached is None:
        cached = extract_level_breakpoints(mm)
        setattr(mm, "_lv1_breakpoints_cache", cached)
    return cached


def project_lv1_remaining_food(
    mm: MapModel,
    state: Any,
    *,
    daily_tile_exp_1team: int = 230,
    daily_tile_exp_2team: int = 480,
    daily_tile_exp_3team: int = 820,
) -> int:
    """Realistic map-agnostic projection of remaining rollover + current food for Lv1 states.

    Once `state.exp >= max_food_exp` (e.g. Lv190 = 18,900 EXP), this is 100% identical to
    `projected_food(mm, state)` (`state.food + (season_days - state.day) * 1600`).
    Before Lv190, it avoids the severe downward bias of `projected_food` (which assumes 0 future
    tile captures) by modeling normal daily AP capture EXP + weekly refreshes.
    """
    eng = mm.eng
    bp = get_lv1_breakpoints(mm)
    max_exp = bp["max_food_exp"]
    max_df = bp["max_daily_food"]
    if state.exp >= max_exp:
        return int(state.food + max(0, eng.season_days - state.day) * max_df)

    exp = int(state.exp + state.weekly_exp_remaining())
    total = int(state.food)
    u_tiers = bp["unlock_tiers"]
    t1_exp = u_tiers[0][0] if len(u_tiers) >= 1 else 1900
    t2_exp = u_tiers[1][0] if len(u_tiers) >= 2 else 5900

    for day in range(int(state.day), int(eng.season_days)):
        if exp < max_exp:
            if day > state.day:
                if exp >= t2_exp:
                    exp += daily_tile_exp_3team
                elif exp >= t1_exp:
                    exp += daily_tile_exp_2team
                else:
                    exp += daily_tile_exp_1team
            lv = eng.level_for_exp(exp)
            total += int(eng.data.level_row(lv)["daily_food"])
        else:
            total += max_df
        if eng.calendar.cycle_of(day + 1) != eng.calendar.cycle_of(day):
            exp += int(eng.weekly_plan.total)
    return total


class Lv1Session(SimSession):
    """Lv1-aware SimSession with controlled weekly claiming for team-birth & rollover tiers.

    Key behavioral upgrades over base `SimSession`:
      1. `hold_weekly_for_birth`: When True and `< 3` teams are unlocked, `end_day()` will NOT
         blindly dump `weekly_pool` if holding part of `weekly_pool` preserves tomorrow's mid-day
         team-birth anchor control WITHOUT sacrificing tonight's `daily_food` tier or letting
         weekly EXP expire at Monday 05:00!
      2. `claim_weekly_items(count, select_team=None)`: Claims exact `count` 100-EXP items after
         explicitly selecting `select_team` (controlling where T1@Lv20 or T2@Lv60 spawns!).
      3. `smart_patrol()`: Before executing `PATROL`, checks if claiming safe weekly items (without
         crossing an unready team unlock) bumps `patrol_grid_count` (+1 grid = +200..250 CP!).
      4. Tracks `unlock_days: dict[int, tuple[int, int]]` (`team_id -> (day, spawn_tile_id)`) and
         `tier_days: dict[int, int]` (`daily_food -> first_day_reached`).
    """

    def __init__(self, mm: MapModel, *, hold_weekly_for_birth: bool = True) -> None:
        super().__init__(mm, weekly_plan=POLICY_OPTIMISTIC_100)
        self.hold_weekly_for_birth = hold_weekly_for_birth
        self.unlock_days: dict[int, tuple[int, int]] = {0: (1, self.s.team(0).tile_id)}
        self.tier_days: dict[int, int] = {}

    def clone(self) -> "Lv1Session":
        base_c = super().clone()
        c = Lv1Session.__new__(Lv1Session)
        c.__dict__.update(base_c.__dict__)
        c.hold_weekly_for_birth = getattr(self, "hold_weekly_for_birth", True)
        c.unlock_days = dict(getattr(self, "unlock_days", {0: (1, mm_start(self.mm))}))
        c.tier_days = dict(getattr(self, "tier_days", {}))
        return c

    def _record_unlocks(self, prev_unlocked: set[int]) -> None:
        for tm in self.s.teams:
            if tm.unlocked and tm.team_id not in prev_unlocked:
                self.unlock_days[tm.team_id] = (int(self.s.day), int(tm.tile_id))

    def next_unlock_threshold(self) -> int | None:
        bp = get_lv1_breakpoints(self.mm)
        unlocked = self.s.unlocked_team_ids
        for exp_req, _lv, tid in bp["unlock_tiers"]:
            if tid not in unlocked:
                return exp_req
        return None

    def can_unlock_next_team_with_weekly(self) -> tuple[bool, int]:
        """Return `(can_unlock, items_needed)` if claiming weekly items right now unlocks next team."""
        nxt = self.next_unlock_threshold()
        if nxt is None:
            return False, 0
        gap = max(0, nxt - int(self.s.exp))
        if gap == 0:
            return False, 0
        pool = sorted(self.s.weekly_pool)
        acc = 0
        cnt = 0
        for val in pool:
            acc += val
            cnt += 1
            if acc >= gap:
                # Never cross TWO team thresholds at once
                return True, cnt
        return False, 0

    def claim_weekly_items(self, count: int, *, select_team: int | None = None) -> int:
        """Claim up to `count` items from `weekly_pool`, optionally selecting `select_team` first."""
        if count <= 0 or not self.s.weekly_pool:
            return 0
        if select_team is not None and select_team in self.s.unlocked_team_ids:
            self._select(select_team)
        claimed = 0
        for _ in range(count):
            if not self.s.weekly_pool:
                break
            prev_u = set(self.s.unlocked_team_ids)
            amt = min(self.s.weekly_pool)
            self.s = self.eng.apply(self.s, Action(ActionKind.CLAIM_WEEKLY, amount=amt), allow_gaps=False).state
            self.lines.append(f"CLAIM_WEEKLY {amt}")
            self._record_unlocks(prev_u)
            claimed += amt
        return claimed

    def maybe_claim_safe_for_patrol(self) -> None:
        """Claim weekly items before PATROL if it raises patrol_grid_count without crossing a team unlock."""
        if not self.s.weekly_pool:
            return
        nxt_u = self.next_unlock_threshold()
        if nxt_u is None:
            # All teams unlocked -> claiming everything immediately maximizes patrol & rollover!
            self.claim_weekly_items(len(self.s.weekly_pool))
            return
        cur_pg = self.eng.patrol_grid_count(self.s)
        pool = sorted(self.s.weekly_pool)
        acc = 0
        best_k = 0
        best_pg = cur_pg
        for k, val in enumerate(pool, 1):
            acc += val
            if self.s.exp + acc >= nxt_u:
                break
            lv = self.eng.level_for_exp(self.s.exp + acc)
            pg = int(self.d.level_row(lv)["patrol_grid_count"])
            if pg > best_pg:
                best_pg = pg
                best_k = k
        if best_k > 0:
            self.claim_weekly_items(best_k)

    def patrol_if_needed(self) -> bool:
        if self.s.daily_patrol_flags and len(self.s.occupied_tiles) >= 5:
            self.maybe_claim_safe_for_patrol()
        return super().patrol_if_needed()

    def _resolve(self, team_id, target, wait, fly):
        prev_u = set(self.s.unlocked_team_ids)
        ok = super()._resolve(team_id, target, wait, fly)
        if ok:
            self._record_unlocks(prev_u)
        return ok

    def end_day(self) -> None:
        """Smart Lv1 end_day: maximize tonight's daily_food & patrol without wasting birth control."""
        nxt_u = self.next_unlock_threshold()
        is_last_day_of_season = int(self.s.day) >= int(self.eng.season_days)
        cycle_refreshes_tonight = (
            not is_last_day_of_season
            and self.eng.calendar.cycle_of(self.s.day + 1) != self.eng.calendar.cycle_of(self.s.day)
        )

        if nxt_u is None or not self.hold_weekly_for_birth or cycle_refreshes_tonight or is_last_day_of_season:
            # Either all 3 teams are already unlocked, or weekly pool would expire tonight!
            self.claim_weekly_items(len(self.s.weekly_pool))
        elif self.s.weekly_pool:
            # Check if claiming weekly items crosses a HIGHER daily_food tier tonight WITHOUT
            # accidentally crossing `nxt_u` (unless crossing `nxt_u` ALSO crosses a higher daily_food tier!).
            cur_df = int(self.d.level_row(self.s.level)["daily_food"])
            pool = sorted(self.s.weekly_pool)
            acc = 0
            best_safe_k = 0
            best_safe_df = cur_df
            for k, val in enumerate(pool, 1):
                acc += val
                if self.s.exp + acc >= nxt_u:
                    break
                lv = self.eng.level_for_exp(self.s.exp + acc)
                df = int(self.d.level_row(lv)["daily_food"])
                if df > best_safe_df:
                    best_safe_df = df
                    best_safe_k = k
            if best_safe_k > 0:
                self.claim_weekly_items(best_safe_k)

        if self.s.daily_patrol_flags:
            self.patrol_if_needed()

        cur_df_final = int(self.d.level_row(self.s.level)["daily_food"])
        if cur_df_final not in self.tier_days:
            self.tier_days[cur_df_final] = int(self.s.day)

        before = self.s.food
        self.s = self.eng.apply(self.s, Action(ActionKind.END_DAY), allow_gaps=False).state
        self.rollover_food += self.s.food - before
        self.lines.append("END_DAY")
        self.patrolled_today = False
        if not self.eng.season_over(self.s):
            self.lines.append(f"Day{self.s.day}")

    def to_sim_session(self) -> SimSession:
        """Convert to a standard `SimSession` (for downstream Stage-2/Stage-3 compatibility once 3 teams are unlocked)."""
        base = SimSession.__new__(SimSession)
        for k in (
            "mm", "eng", "d", "lines", "purchased", "patrolled_today",
            "total_otm", "wm_gained", "camp_food_gained", "supply_saved",
            "rollover_food", "bagua_day",
        ):
            setattr(base, k, getattr(self, k))
        base.s = self.s.clone()
        base.lines = list(self.lines)
        return base


def mm_start(mm: MapModel) -> int:
    return int(mm.start_tile)
