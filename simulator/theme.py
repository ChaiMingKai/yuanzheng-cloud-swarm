"""Shared simulator palette, labels, layout metrics, and foldable section widget."""
from __future__ import annotations

import tkinter as tk

BG = "#12141a"
PANEL = "#191c24"
FG = "#dfe3ec"
MUTED = "#8b93a7"
ACCENT = "#e2b04a"
WARN = "#ff8080"

# 地块类型 -> (颜色, 中文名)
TYPE_STYLE = {
    101: ("#5a5f6d", "屏障"),
    201: ("#9fb4d8", "普通战斗"),
    202: ("#ff5d5d", "首领"),
    203: ("#c07dff", "试炼场"),
    302: ("#ffd166", "远征商人"),
    303: ("#63d2a3", "遗迹石板"),
    304: ("#41e07a", "瞭望塔"),
    305: ("#41d5e0", "传送点"),
    306: ("#4aa3ff", "远征营地"),
    901: ("#ff9f43", "历练之地"),
}

LAYERS = [
    ("level", "地块等级"),
    ("tile_id", "地块 ID"),
    ("coords", "游戏坐标"),
    ("neighbors", "相邻地块"),
    ("teleport", "传送点连线"),
    ("boss", "首领"),
    ("camp", "远征营地"),
    ("tower", "瞭望塔"),
    ("tower_range", "瞭望塔影响范围"),
    ("medal", "徽章 / 粮草增益"),
    ("trial", "试炼场"),
    ("merchant", "远征商人 / 金箱子"),
    ("accessory", "饰品地块"),
    ("legal", "可行目标（手动模拟）"),
    ("tablet", "遗迹石板"),
    ("lilian", "历练之地"),
    ("barrier", "屏障"),
    ("other", "其他特殊地块"),
    ("occupied", "已占领（模拟）"),
]

#: The built-in RECOMMENDATION, used when the user has never saved one of their
#: own.  v23 demoted it from "what the app always opens with" to "what the app
#: opens with until you tell it otherwise" -- 保存当前图层为默认 stores whatever
#: is on screen, and that wins from the next launch onward.  Nothing is removed
#: from `LAYERS` and no tile is reclassified.
DEFAULT_LAYERS = ("occupied", "legal", "accessory", "merchant", "boss", "camp")

# 证据等级 -> 中文说明（标签本身保留英文，它们是证据系统标识符）
EVIDENCE_CN = {
    "CONFIRMED_CONFIG": "客户端配置确认",
    "CONFIRMED_CLIENT_CODE": "客户端代码确认",
    "CONFIRMED_ASSET": "客户端资源确认",
    "CONFIRMED_PROTOCOL": "协议定义确认",
    "CONFIRMED_TEXT": "游戏内规则文本确认",
    "VIDEO_CONFIRMED": "实机视频确认",
    "SCREENSHOT_CONFIRMED": "官方截图确认",
    "USER_CONFIRMED": "用户实测确认",
    "MULTI_SOURCE_SUPPORTED": "多来源支持",
    "DERIVED_FROM_CONFIRMED_DATA": "由已确认数据推导",
    "HIGH_CONFIDENCE": "高置信（未完全闭环）",
    "INFERRED_STRONG": "强推断",
    "INFERRED_WEAK": "弱推断",
    "UNVERIFIED_SERVER_SIDE": "服务器侧未验证",
    "SERVER_DYNAMIC": "服务器动态下发",
    "UNKNOWN": "未知",
}

UNRESOLVED_TEXT = "无法精确计算"

# 求解结果状态 -> (中文, 颜色)。标签本身保留英文：它们是结果格式的标识符。
STATUS_CN = {
    # v18: which optimum, not just "optimal". A local-horizon proof says nothing
    # about the season, and the label has to say so where a person will read it.
    "LOCAL_HORIZON_PROVEN_OPTIMAL": ("本时域内已证明最优（非赛季路线）", "#4ade80"),
    "SEASON_PRIMARY_PROVEN_OPTIMAL": ("赛季目标：经验已证明最优", "#4ade80"),
    "SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL": ("赛季目标：全部优先级已证明最优", "#4ade80"),
    "BEST_FOUND": ("当前最优（未证明）", "#ffd166"),
    "CONDITIONAL": ("依赖未封板规则", "#ff8080"),
    "INTERRUPTED_BEST_FOUND": ("已手动中止，保留当前最优", "#ffd166"),
}

#: what each status is allowed to mean, shown under the label so the
#: distinction between a local proof and a season proof cannot be lost.
STATUS_NOTE_CN = {
    "LOCAL_HORIZON_PROVEN_OPTIMAL":
        "只在本时域内最大化经验，未证明属于整赛季最优路线。",
    "SEASON_PRIMARY_PROVEN_OPTIMAL":
        "最终令状经验已证明最大；金箱子 / 饰品 / 周任务次数在并列路线中尚未证明最优。",
    "SEASON_LEXICOGRAPHIC_PROVEN_OPTIMAL":
        "并列集合已全部搜索，四级目标均已证明最优。",
    "BEST_FOUND": "搜索因限制停止或仍有差距，数值仅为下界。",
    "CONDITIONAL": "结果依赖尚未封板的规则，未被证明与结果无关。",
    "INTERRUPTED_BEST_FOUND":
        "用户中止了搜索。路线真实且已回放验证，但不主张任何最优性。",
}

# 动作类型 -> 中文（展示用；动作本身由规则引擎产生）
ACTION_CN = {
    "MOVE": "移动", "JUMP": "跳格子", "OCCUPY": "挑战 / 占领", "TRADE": "远征商人交易",
    "TRAIN": "历练之地", "TELEPORT": "固定传送", "SCROLL_TELEPORT": "飞雷神",
    "CLAIM_WEEKLY": "领取周任务", "END_DAY": "结束当天（05:00）", "SELECT_TEAM": "切换队伍",
    "PATROL": "巡逻",
}

# ---------------------------------------------------------------- layout
#: The map is the workspace.  Both side panels fold away to a narrow rail so it
#: can have almost the whole window, and folding one reclaims its width for the
#: canvas rather than leaving a blank column behind -- the panel is
#: `pack_forget`-ed outright, not merely emptied.
LEFT_PANEL_WIDTH = 268
LEFT_INNER_WIDTH = 252
RIGHT_PANEL_WIDTH = 490
RAIL_WIDTH = 44
#: below this the map stops being usable, and a sidebar is folded to protect it
MIN_MAP_WIDTH = 420

#: v21.  Heights in TEXT LINES, not pixels, so they scale with the font and
#: survive a DPI change.  Both widgets they size are read-only and scroll
#: internally; the point is that neither ever changes height, because every
#: pixel they gain or lose moves 执行选中动作 somewhere else on the screen.
#: Following a video means clicking that button dozens of times, and a button
#: that moves between an OCCUPY preview and a PATROL preview has to be hunted
#: for every single time.
STATUS_LINES = 14
PREVIEW_LINES = 11
#: the pinned current-state block at the top of 手动 (v24). In LINES, so it
#: scales with the font and never resizes the log beneath it.
MANUAL_SUMMARY_LINES = 9

#: Widget classes that scroll THEMSELVES and must keep their own wheel.
#: Tk's class bindings for these do not call `break`, so without this list the
#: `all`-tag router would fire afterwards and scroll the left column as well --
#: the box under the cursor and the panel behind it moving at once.
SELF_SCROLLING_CLASSES = frozenset({"Text", "Listbox", "Treeview", "TCombobox"})

#: Team marker palette.  Colour is a *secondary* cue only -- every marker also
#: carries its team number, and the selected one additionally gets a ring and a
#: pointer, so the distinction survives both a colourblind reader and a
#: greyscale screenshot.
TEAM_COLOURS = ("#ffd166", "#7bdff2", "#b388ff")
TEAM_INK = "#12141a"

ROUTE_PATH_COLOUR = "#ffd166"
ROUTE_TARGET_COLOUR = "#ff6ec7"
ROUTE_TRAIL_COLOUR = "#7bdff2"

# 拆包证据扫描结论等级 -> 中文（标签本身保留英文，它们是证据系统标识符）
# v12 blocker 结论等级 -> 中文（标签本身保留英文）
V12_STATUS_CN = {
    "CLOSED": "已闭环",
    "STRONG_CLIENT_EVIDENCE": "客户端强证据，服务器最终裁决",
    "SERVER_AUTHORITATIVE": "客户端只发请求，数值/合法性由服务器决定",
    "SERVER_ONLY": "客户端无相关逻辑，纯服务器行为",
    "UNKNOWN": "未知",
}

SWEEP_CN = {
    "CLOSED": "客户端已完全确定",
    "PARTIALLY_RESOLVED": "部分确定",
    "SUPPORTS": "客户端强支持，服务器为准",
    "DOES_NOT_RESOLVE": "已检索，客户端无法判定",
}


def ev_cn(tag) -> str:
    if not tag:
        return ""
    return f"{EVIDENCE_CN.get(tag, tag)} [{tag}]"


class Collapsible:
    """One foldable section of the left column.  Presentation only.

    It owns a header label and a body frame and does exactly one thing: pack the
    body or forget it.  No game state, no session, no engine -- so collapsing a
    section cannot change a number, and `test_collapsing_a_section_changes_no_game_state`
    is true by construction rather than by inspection.

    Folded state is remembered on the `App` for the whole run of the program, so
    walking a route with 图层 and 验证检查点 folded away stays that way across
    mode switches.  Nothing is written to disk: the simulator has no settings
    file, and inventing one for a chevron would be a new dependency on a new
    format for a UI preference.
    """

    def __init__(self, parent, key: str, title: str, *, expanded: bool = True,
                 top: int = 14, on_toggle=None) -> None:
        self.key = key
        self.title = title
        self.on_toggle = on_toggle
        self._expanded = bool(expanded)
        self.header = tk.Label(parent, bg=PANEL, fg=ACCENT, cursor="hand2",
                               font=("Microsoft YaHei", 9, "bold"), anchor="w", padx=10)
        self.header.pack(fill="x", pady=(top, 2))
        self.body = tk.Frame(parent, bg=PANEL)
        self.header.bind("<Button-1>", lambda e: self.toggle())
        self._render()

    @property
    def expanded(self) -> bool:
        return self._expanded

    def set(self, value: bool) -> None:
        self._expanded = bool(value)
        self._render()
        if self.on_toggle is not None:
            self.on_toggle()

    def toggle(self) -> None:
        self.set(not self._expanded)

    def _render(self) -> None:
        self.header.config(text=("▼ " if self._expanded else "▶ ") + self.title)
        if self._expanded:
            # `after=` keeps the body immediately under its own header when a
            # section is re-opened, instead of jumping to the end of the column
            self.body.pack(fill="x", after=self.header)
        else:
            self.body.pack_forget()

