# YUANZHENG-SOLVER

Multi-season deterministic rules engine, interactive Tk simulator, and strictly isolated 3-layer map-agnostic route optimizer for **忍界远征** (Seasons 23 through 26+).

## 项目目标（求解器打底 → AI 分析突破）

本项目采用“**通用求解器打底 + AI 诊断分析突破**”的两阶段工作流：

1. **求解器打底**：在纯零参考（D0）、不硬编码赛季坐标/天数的前提下，通过三层隔离优化器与云端并行搜索，稳定产出接近极限的高分底座路线、多样化拓扑山头以及 5 项损耗体检数据（OTM、营地、战勋、兵粮、商人/低效格）。
2. **AI 分析突破**：基于求解器产出的底座路线与体检数据，由 AI 深入诊断结构性失分瓶颈，设计跨山谷重构或新的通用策略插件/宏算子，并在严格规则引擎双验下持续突破高分上限。

## 求解约定

<a id="day-zero"></a>

### 新赛季 D0 求解流程

1. **继承规则。** 以上一季已确认的机制为基础，只修改新赛季公告明确调整的条目。战勋从 S23 的 +50% 调整至 S24 的 +40%，S25/S26 未公告新变化，继续用 +40%。已知的代码偏差单独处理。
2. **换入当季数据。** 更新地图格子、传送配对、塔位、赛程和营地日期。起点、首日可用粮草、购买经验按这次开局设置。尚未拿到的参数用标明假设的场景先算。
3. **D0 从零搜索。** 直接规划全季，用规则引擎回放候选路线并给出开局走法。无需等待其他玩家通关或提供路线。参数更新后重算受影响的部分。
4. **按需复核。** 有实战记录时可用于检验预测，发现不一致时定位最早的差异。视频还原不影响开跑时间。

### 周常经验

**周常经验已结案。** S23–S26 每周按 500 经验求解一次。`100×5` 和 `100×3＋200` 的最高可达纯经验相同。保留现有路线格式，无需按领取面额分开搜索、导出两份路线或请玩家确认任务列表。详见下方的[周常经验说明](#weekly-exp)和 [S25 规则确认清单](season_data/s25/README.md)。

## Quick Start

Requires Python 3.11+ (3.12 recommended for prebuilt `numba` + `ortools` wheels).

```powershell
python -m pip install -r requirements.txt
```

### Launch Simulator

```powershell
# S24 (default), or specify --season 23 / 24 / 25 / 26
python -m simulator
python -m simulator --season 25 --route best
python -m simulator --season 26 --route best

# Or double-click on Windows:
.\scripts\run_simulator.bat
```

### Run Solver, Aggregator & Verifier

```powershell
# Inspect CLI subcommands and registered Layer 3 prior plugins
python -B -m solver --help
python -B -m solver priors

# Pure D0 zero-seed solve with stall switching, early exit, and JSON telemetry
python -B -m solver solve --season 25 --purchase-exp 0 --start-grid 5442 --starting-food 6800 --playable-days 97 --shard-index 0 --shard-count 4 --priors auto --seed-mode zero_seed --seconds 60 --stall-switch-seconds 20 --stall-exit-seconds 45 --out-dir solver_outputs/s25_shard0

# Aggregate multiple shard outputs: deduplicate, select diverse peaks, run cross-topology crossover + unbiased LNS, and double-verify
python -B -m solver aggregate --inputs solver_outputs/s25_shard0 solver_outputs/s25_shard1 --season 25 --purchase-exp 0 --start-grid 5442 --starting-food 6800 --playable-days 97 --seconds 60 --out-dir solver_outputs/s25_final --summary-md solver_outputs/s25_final/leaderboard.md

# Strictly replay and verify any route file against sealed RulesEngine
python -B -m solver verify routes/S26_Lv1_0Buy_64718.txt --season 26 --purchase-exp 0 --verify-trial-loadout
```

### Cloud Parallel Search (GitHub Actions & Colab)

- **GitHub Actions (`.github/workflows/cloud_search.yml`)**: Trigger via **Actions → Cloud Parallel Search → Run workflow**. Runs a 3-stage funnel:
  - **Stage 0 (`preflight`)**: Restores pip + Numba JIT cache and runs fast hygiene + isolation + physics smoke gates (~1 min).
  - **Stage 1 (`explore`)**: Launches up to 20 parallel `ubuntu-latest` shards (`fail-fast: false`), automatically dispatching orthogonal Layer 3 prior combinations with stall switching and early exit.
  - **Stage 2 (`aggregate`)**: Collects all completed shard artifacts (even if individual shards time out), runs `python -m solver aggregate`, writes the Markdown leaderboard + 5-item loss audit table directly to `$GITHUB_STEP_SUMMARY`, and uploads the verified champion bundle.
- **Google Colab (`scripts/colab_cloud_search.py`)**: Run multi-core local shards using the exact same CLI with periodic best-route sync to Google Drive:

```bash
python -B scripts/colab_cloud_search.py --season 25 --purchase-exp 0 --start-grid 5442 --starting-food 6800 --playable-days 97 --shards 4 --stage1-minutes 20 --stage2-minutes 10 --drive-sync-dir /content/drive/MyDrive/yuanzheng_runs/s25
```

### Run Tests

`pyproject.toml` pins `testpaths = ["tests"]` so `pytest` never scans `results/` or `scratch/`.

```powershell
# Core solver, isolation, hygiene, bounds, torture oracles, and S26 verification suite
python -B -m pytest -q tests/test_repo_hygiene.py tests/test_architecture_isolation.py tests/test_fast_sim.py tests/test_bounds.py tests/test_no_artificial_limits.py tests/test_torture_a.py tests/test_torture_b.py tests/test_s26.py tests/test_aggregate_e2e.py

# Full tests/ directory (note: read-only rules_engine seal hash & legacy S23/S24 simulator route tests remain untouched)
python -B -m pytest -q tests
```

## Architecture

The optimizer under `solver/` enforces a **strictly unidirectional 3-layer isolation architecture** guarded by AST static checks in `tests/test_architecture_isolation.py`:

| Layer / Directory | Role & Isolation Boundary |
| --- | --- |
| **Layer 1: Zero-Bias Physics & Bounds** | `solver/model.py`, `solver/fast_sim.py`, `solver/_fast_kernel.py`, `solver/bounds.py`, `solver/verify.py`, `solver/budget.py`, `solver/core/*` — legal transition engine, cache-line-packed nogil bitboard evaluator (100k+ evals/s), lossless dual upper bounds, exact Pareto dominance, and strict `RulesEngine` dual-verifier. Zero imports from Layer 2/3; zero heuristic weights. |
| **Layer 2: Unbiased Search Core** | `solver/search_core/` (`window_solver.py`, `surgical.py`, `operators.py`, `lns_engine.py`, `aggregate.py`, `telemetry.py`, `economics.py`) with compatibility facades `solver/subproblem.py` & `solver/lns.py` — optimizes solely on real rules and `(pure_exp, food_left, -total_otm)` + structural diversity. Includes 3 map-agnostic graph macro operators (Territory Boundary Re-partition, 8–30 Tile Corridor/Block Destroy & Repair, Cross-Topology Crossover). Imports only Layer 1 and the abstract `solver.priors.registry` interface. |
| **Layer 3: Pluggable Priors** | `solver/priors/` (`registry.py`, `_parametric_engine.py`, `_milp_beam_engine.py`, `plugins/*.py`) with compatibility facade `solver/master_plan.py` — isolated, dynamically discovered prior plugins (`fast_bagua_wm`, `low_otm_stroke`, `camp_tier_rush`, `balanced_sectors`, `unbiased_control`, `small_map_milp_beam`), each declaring explicit `PriorGene` parameters. Plugins never import each other; deleting any single plugin does not break core execution or tests. |
| `rules_engine/` | Read-only sealed deterministic rules engine, movement model, weekly plans, and cross-season data adapter (zero reverse dependency on `solver/` or `simulator/`) |
| `simulator/` | Read-only modular Tk GUI (`app.py`, `canvas.py`, `route_panel.py`, `manual_panel.py`, `inspector_tabs.py`) |
| `canonical/` & `season_data/` | Read-only canonical rules, map lattices, economy, levels, and verified S23–S26 season profiles |
| `assets/maps/` | Offline high-resolution S23–S26 transparent maps (`Map27`–`Map30`) and clean sprites |
| `routes/` | Read-only curated replay-verified benchmark routes for post-hoc comparison and test suites |
| `config/` | User-editable runtime settings (`solver_config.json`, `ui_settings.json`) |
| `tests/` | Hygiene, 3-layer AST isolation, physics parity, bounds, unbounded budget, torture oracles, S26, and aggregate E2E tests |

## Curated Benchmark Routes

Bundled routes in `routes/` are read-only post-hoc references (never accessed by `solver/`):

- **S23 (Map 27):** `routes/S23_Lv1_0Buy_65000.txt` · `routes/S23_Lv190_67325.txt`
- **S24 (Map 28):** `routes/S24_Lv1_0Buy_64791.txt` · `routes/S24_Lv190_67112.txt`
- **S25 (Map 29):** Verified against S25 Day 1–94 live footage; see [S25 规则确认清单](season_data/s25/README.md).
- **S26 (Map 30):** `routes/S26_Lv1_0Buy_64713.txt` · `routes/S26_Lv1_0Buy_64718.txt`

<a id="weekly-exp"></a>

## 周常经验与领取时机

**适用条件**　每级 100 经验，每周 500 经验可在刷新前自由安排领取，领取本身不耗资源。以赛季结束时的纯经验为目标。回放时仍按原始奖励逐笔领取，一笔 200 不能分两次领。

| 等级变化 | 对路线的影响 |
| --- | --- |
| 20、60 级 | 新队在升级时当前选中队伍的位置出生。低等级开局要安排好跨级时机和位置。 |
| 5、15、30、45、70、100、140、190 级 | 每日粮草升档，次日 05:00 按当时等级发放。 |
| 10 至 100 级，每 10 级 | 巡逻上限增加一格，从 5 格升到 15 格。 |

达到 190 级后，队伍已全部解锁，日粮和巡逻上限都已封顶。每周刷新前或赛季结束前领满即可。低等级时，若在同一位置连续领取，中间不插入其他操作，59 级领 200 与连领两次 100 都会在原地解锁第三队，最终到 61 级。

**为什么分时领取也不提高最优分**　把五次 100 按时间排好。选相邻两次合为一次 200，在较早的时刻领取。只在这两次之间暂时高一级，日粮和巡逻收益只可能持平或增加。需要避开原路线处于 19 或 59 级的间隔，以免提前解锁队伍。经验只增不减，每领 100 必升一级，四个间隔中每个敏感等级至多出现在一个间隔里，总能选到安全的一对。反过来，任意一次 200 都可在五次 100 的方案中用同一时刻的两次 100 复现。

**回放记录**　历史 S25 两条对照路线均从 5733 出发，15 个周常周期均连续领满。将每组五次 100 改为三次 100 加一次 200 后，97 天回放结果一致（旧规则下 Lv1 为 67,314 分、剩 10 粮，Lv190 为 70,254 分、剩 2 粮；该两条旧路线已随规则修正移除）。引擎里的 `OPTIMISTIC_100` 和 `GUARANTEED` 用于识别领取格式，标签本身不表示分数存在差距。
