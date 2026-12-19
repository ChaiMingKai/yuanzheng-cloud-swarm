# S26 规则与地图资料

这份目录来自在线 MuMu 模拟器中的 `com.tencent.hyrzol`。采集时间为 2026-12-18，客户端版本 `3.85.92`，资源版本 `3.85.92.213`。完整 APK、原始 `Release/android` 资源、APK 解包目录和 UnityKH1FS 解码结果保存在 [C:/Users/chaim/WORK/naruto-hyrzol-dump-s26](C:/Users/chaim/WORK/naruto-hyrzol-dump-s26)。采集过程没有复制聊天、支付或账号敏感目录。

## 已确认的 S26 资料

- 赛季 26，地图 30，主题「金刚如意」
- 时间为 `2026/12/18 5:00` 至 `2027/3/18 5:00`，已确认赛季可玩天数 `90` 天
- 令状每级 100 经验，行动恢复 6，行动上限 18，营地次数 1，协战次数 3，队伍增益上限 6；其余未公告变更的机制默认沿用 S25 已确认规则
- 地图共 1,605 格，其中 1,481 格可通行，124 格屏障；已补建并接入与 S25 客户端几何对齐一致的高清透明底图 `assets/maps/Map30_HD_transparent.png`（`6820×5407`）
- 地图类型为 1,302 普通战斗、7 首领、18 试炼、40 商人、60 石板、6 瞭望塔、30 传送点、15 营地、3 历练之地
- 传送点为 15 对双向端点
- 瞭望塔 6 座，客户端配置覆盖 70 个格子。当前账号只读读取到 2543/2815 为兵粮（10 次）、3638/3722 为战勋（8 次）、5325/5334 为迅疾（5 次）
- 令状等级表共 200 级。S26 的每日粮草、巡逻格数和队伍数与 S25 客户端表一致
- 客户端营地奖励粮草为第 1 至第 5 档 `300、250、200、150、100`。阶段日期已按用户提供的 S26 官方公告确认
- 当前账号起点为 `4730`，已确认开局粮草为 `6,800`（`800` 基础 + `6,000` 种菜小屋），购买经验 `0`（0 级极限路线）

## 文件说明

- `S26_SEASON_STATIC.json` 赛季原始配置
- `tile_details.json` 1,605 格的坐标、地形、邻接、奖励和特殊格信息
- `season_profile.json` 求解器使用的结构化配置
- `canonical/season_archive/season26.json` 地图归档，可用于离线校验
- `S26_LEVELS.json` 令状等级表
- `S26_REWARD_POOLS_CONFIG_VERIFIED.json` 客户端奖励池及物品
- `S26_TOWER_GRIDIDS_VERIFIED.json` 瞭望塔覆盖格
- `S26_TELEPORTS_VERIFIED.json` 传送配对
- `special_tiles.json` 首领、塔、营地、徽章、试炼和装饰物索引
- `S26_CLIENT_RULES.json` 客户端规则文案、格子摘要、活动窗口和 S26 通行证奖励
- `S26_STATUS.json` 来源哈希、验证状态和未决动态字段
- `S26_LIVE_MAP_STATE.json` ADB 只读读取的起点与瞭望塔增益
- `live_evidence/` ADB 截图证据，不包含移动或占领操作
- `C:/Users/chaim/WORK/yuanzheng-solver/assets/maps/Map30_HD_transparent.png` S26 高清透明底图（6820×5407）
- `C:/Users/chaim/WORK/yuanzheng-solver/routes/S26_Lv1_0Buy_64713.txt` 当前最高候选路线（纯经验 64,713，Lv648，余粮 14，占领 1,032 格，15/15 营地共 3,800，战勋 2,228，八卦第 13 天）
- `C:/Users/chaim/WORK/yuanzheng-solver/results/s26_full_simulation/README.md` 完整回放结论
- `C:/Users/chaim/WORK/yuanzheng-solver/results/s26_full_simulation/daily.csv` 逐日账本
- `map30_smallmap.png` 当前客户端小地图
- `season_name_26.png` 当前客户端赛季标题图

## 验证边界

S25 的 1,701 条地图记录用同一套字段映射逐条回放并完全匹配现有归档。S26 数据已做 protobuf 解析、类型计数、邻接互反、传送互配、徽章跳转、塔覆盖和奖励池交叉检查。当前资料已经接入 D0 求解与 90 天离线回放。

当前 S26 静态归档与现有 S23–S25 密封引擎保持分离。实时读取与用户确认参数已补入当前账号的起点（`4730`）、开局粮草（`6,800`）、可玩天数（`90`）、六座瞭望塔增益及官方营地阶段日期。当前候选路线 `S26_Lv1_0Buy_64713.txt` 已覆盖全部 `15/15` 处营地（累计 3,800 粮草）并通过通用校验器、求解器校验器与无头回放引擎三方核对，仍属于离线搜索与组合优化候选最高分，不宣称数学全局最优。

