"""Offline inventory. The search entrypoints never import this module."""
import hashlib
import json
import sys

from scripts.s25_account import START_TILE
from solver.alternative.run import BASE, audit

METHOD = {
    "run": "分叉末端去重",
    "detours": "自由终点与营地支线",
    "cruise": "远近岸航路独立排列",
    "refine": "跨队窗口重铺",
    "colony": "双队任务变异与卷轴补给估价",
    "ferry": "第二对传送门返岸",
    "relay": "迅疾塔接力后异门返岸",
    "coast": "按剩余区域接入成本筛选",
}


def collect(root, replay=False):
    for path in sorted(root.glob("*/*.txt")):
        report = path.with_suffix(".json")
        if not report.is_file():
            continue
        data = json.loads(report.read_text(encoding="utf8"))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == data["sha256"], path
        assert data["allow_gaps"] is False
        assert [row[0] for row in data["daily"]] == list(range(1, 98))
        assert len(data["weekly"]) == 15 and set(data["weekly"].values()) == {500}
        solver = data["solver"]
        assert solver["closed_days"] == 97 and solver["purchase_exp"] == 19000
        assert data["wm_gained"] == solver["war_merit_bonus"]
        if replay:
            check = audit(path)
            for field in ("solver", "daily", "actions", "allow_gaps", "sha256"):
                assert check[field] == data[field], (path, field)
            assert {str(k): v for k, v in check["weekly"].items()} == data["weekly"]
        cmd = data["command"]
        module = cmd[cmd.index("-m")+1].split(".")[-1]
        yield dict(path=path.relative_to(root).as_posix(), method=METHOD[module],
                   pure=solver["pure_exp"], left=solver["food_left"], occupied=solver["occupied_count"],
                   otm=solver["total_otm_food"], merit=solver["war_merit_bonus"],
                   supply=data["supply_saved"], bagua=solver["bagua_day"], camp=solver["camp_food"],
                   actions=data["actions"], search_s=round(data["search_s"], 2),
                   elapsed_s=round(data["elapsed_s"], 2), command="python "+" ".join(cmd[1:]),
                   sha256=data["sha256"])


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    items = sorted(collect(BASE, replay="--replay" in sys.argv), key=lambda r: -r["pure"])
    lines = [
        "# S25 独立航路搜索记录", "",
        f"起点 {START_TILE}，首日粮草 6800，买 19000 经验。按 97 天、15 个周常周期各 500 经验验收。"
        "得分均已扣除买入，按严格回放结果排序。目标为 70601。", "",
        "每次搜索均从空地图独立生成，进程内候选共享当次生成的状态。"
        "表中只列已由全量引擎逐指令执行且通过第二次回放比对的路线。"
        "耗时从该搜索进程开始计至当条成绩验收结束，包括同进程中之前的分支。"
        "日志中只有 verified 行是终局成绩。", "",
        "| 路线 | 方法 | 纯经验 | 余粮 | 占领 | 指令 | 八卦日 | 重走粮 | 营地粮 | 战勋 | 兵粮节省 | 搜索秒 | 含验收秒 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    ]
    for row in items:
        lines.append("| [{path}]({path}) | {method} | {pure} | {left} | {occupied} | {actions} | "
                     "{bagua} | {otm} | {camp} | {merit} | {supply} | {search_s:.2f} | {elapsed_s:.2f} |".format(**row))
    if items:
        lines += ["", "## 过程记录", ""]
        high = -1
        for row in sorted(items, key=lambda r: (list(METHOD.values()).index(r["method"]), r["elapsed_s"])):
            if row["pure"] <= high:
                continue
            jump = "" if high < 0 else f"，提高 {row['pure']-high} 点"
            trace = row["path"].split("/")[0]
            label = row["method"]
            if trace.startswith("coast"):
                label += "，保留可选连接格" if row["path"].endswith("full.txt") else "，移除可选连接格"
            lines.append(f"- [{trace}]({trace}.log) {label}，得到 {row['pure']}{jump}。")
            high = row["pure"]
        if high < 70601:
            lines += ["", f"本分支距 70601 仍差 {70601-high} 点。"]
    lines += ["", "## 搜索命令", "",
              "在仓库根目录运行，复现时请换用未使用过的输出名。"
              "整数规划限时可能使相同参数产出不同路线。", "", "```powershell"]
    lines += list(dict.fromkeys(row["command"] for row in items))
    lines += ["```", "",
              "forks01 的第二个传送门分支在扫尾期间中断，没有产出完整路线。"
              "refine01 最初使用全量移动枚举，后续代码加入指定移动类型的求解加速。"
              "所有验收仍使用新建的未加速引擎。", "",
              "单条 JSON 含逐日快照、周常、封存信息、命令、时间和摘要。"
              "汇总见 [summary.json](summary.json)。[算法说明](../../solver/alternative/README.md) 介绍各入口。"
              "运行 `python -X utf8 -m solver.alternative.report --replay` 可对目录内已登记路线独立复核。", ""]
    (BASE/"README.md").write_text("\n".join(lines), encoding="utf8")
    (BASE/"summary.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(items), "routes", items[0]["pure"] if items else None)


if __name__ == "__main__":
    main()
