# 远征求解约定

## 核心项目目标（求解器打底 → AI 分析突破）

- **两阶段定位**：本项目从一开始的目标不是单靠纯求解器暴力刷穿人类极限录屏，而是分两阶段协同推进：
  1. **求解器打底（D0 通用高分底座）**：保持纯零参考与跨赛季通用性，快速稳定产出接近极限（约 98%+ 水平）且通过封存引擎双验的多山头候选路线，并同步输出 5 项损耗体检与精确评估遥测；达到高水准底座即可收口交付，避免在启发式参数微调上无限空耗。
  2. **AI 分析突破（诊断驱动跃升）**：基于求解器产出的底座路线、多山头对照与 5 项体检证据，由 AI 定位结构性失分根因（如分段 OTM、营地档位、战勋/兵粮时机、商人覆盖），提出定向重构思路或抽象出新的通用第 3 层流派 / 第 2 层宏算子，再经回放验通实现分数突破。

## 赛季与规则约定

- 新赛季以 **D0 直接求解** 为目标。以最近一季已确认的规则为基础，仅按新公告修改明确变更的条目。公告未提及的机制默认沿用，不逐季追问。沿用的是已确认的规则，旧代码与规则冲突时记录为实现问题。
- 加载当季地图、赛程和账号开局参数后，从零搜索并回放候选路线。缺个别参数时用明确标注的候选值先算，实际值到位后更新受影响的路线。无需人工路线、历史高分或视频。已有录像只用于可选的事后核对。见 [D0 求解流程](README.md#day-zero)。
- [周常经验](README.md#weekly-exp)已结案。现有规则下每周按 500 经验求解，`100×5` 和 `100×3＋200` 的最高可达纯经验相同。不要为面额重复搜索、重复导出或向玩家追问。低等级仍要安排 20、60 级的出生位置、日粮升档和巡逻时机。仅在影响上述结论的规则改变时重新评估。
- 核对 S25 时先读 [S25 规则确认清单](season_data/s25/README.md)。区分人工路线、旧基准路线和当前账号的开局条件。

## 三层物理隔离架构红线

- **封存与只读资产不可修改**：`rules_engine/`、`canonical/`、`season_data/`、`simulator/`、`routes/` 一律只读；`solver/` 严禁读取历史人工路线或硬编码特定赛季塔号、地块坐标与天数阈值。
- **第 1 层（纯物理与无损数学层）**：`solver/model.py`、`solver/fast_sim.py`、`solver/_fast_kernel.py`、`solver/bounds.py`、`solver/verify.py`、`solver/budget.py`、`solver/core/*`。只负责合法性推演、紧凑位图执行、无损上界与精确帕累托支配；严禁导入第 2/3 层，严禁塞入任何启发式打分或策略过滤。
- **第 2 层（无偏见核心优化层）**：`solver/search_core/*`（经 `solver/subproblem.py`、`solver/lns.py` 对外兼容）。只以真实规则和 `(pure_exp, food_left, -total_otm)` 及结构多样性驱动优化；严禁硬编码天数/等级/效率切刀，严禁直接导入任何具体策略实现，只能经 `solver/priors/registry.py` 抽象注册表接收初始候选。
- **第 3 层（可插拔策略草稿箱）**：`solver/priors/plugins/*.py`（经 `solver/master_plan.py` 对外兼容）。所有新增启发式思路**只能**作为独立插件放进 `solver/priors/plugins/`，显式声明 `PriorSpec` 与 `PriorGene` 可调基因参数，并保留无偏见对照组参与赛马；插件之间严禁互相导入，删除任意单个插件不得破坏核心运行与测试。
- **变更必过门禁**：任何改动须通过 `tests/test_architecture_isolation.py`、`tests/test_no_artificial_limits.py` 与 `tests/test_repo_hygiene.py`，所有产出路线必须通过封存 `RulesEngine` 严格回放验通（`allow_gaps=False, track_trial_buffs=True`）。

## 云端并行跑路约定

- 公共仓库优先使用 `.github/workflows/cloud_search.yml`（Stage 0 门禁 → Stage 1 最多 20 路 `ubuntu-latest` 正交拓扑赛马 → Stage 2 `python -m solver aggregate` 跨山头杂交与严格双验），默认纯 D0 零参考（`warm_start_route` 留空）。
- 所有云端/Colab 任务统一启用 `--stall-switch-seconds` 与 `--stall-exit-seconds` 防止停滞空转，并输出 `--telemetry-json` 5 项损耗体检指标用于独立归因。
- 在 Google Colab 运行多核长搜时使用 `scripts/colab_cloud_search.py`，并配置 Drive 定时同步目录防止断连丢进度。
