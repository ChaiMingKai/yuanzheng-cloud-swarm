# Yuanzheng Cloud Swarm (GitHub Actions 80-vCPU Runner)

Dedicated public compute repository for offloading heavy **S26 (Lv1 0-Buy)** and **S25 (Lv1 & Lv190)** OR-Tools CP-SAT + Numba route optimization sweeps onto GitHub-hosted `ubuntu-latest` runners (**4 vCPUs / 16 GB RAM × up to 20 concurrent jobs = 80 vCPUs**), keeping the local laptop free for AI analysis and macro design.

> **Security**: Runs exclusively on GitHub-hosted `ubuntu-latest` via `workflow_dispatch` (no `self-hosted` runners, no `pull_request` code execution, no secrets or game art assets).

## Quick Start (`gh` CLI)

### 1. Trigger a 20-runner (80 vCPU) wave
```powershell
# Quick end-to-end smoke check (~3 min, 2 runners: S26 + S25)
gh workflow run mega-swarm.yml -R ChaiMingKai/yuanzheng-cloud-swarm -f preset=smoke_test -f time_scale=fast -f cp_workers=1

# Full 20-runner S26 + S25 combined wave (12 S26 + 8 S25 = 80 vCPUs)
gh workflow run mega-swarm.yml -R ChaiMingKai/yuanzheng-cloud-swarm -f preset=both_s26_s25 -f time_scale=standard -f cp_workers=1

# All 20 runners focused purely on S26 Lv1 (40 concurrent deterministic sweeps!)
gh workflow run mega-swarm.yml -R ChaiMingKai/yuanzheng-cloud-swarm -f preset=s26_top20 -f time_scale=deep -f cp_workers=1

# 12 runners focused purely on S25 (6 Lv190 + 6 Lv1)
gh workflow run mega-swarm.yml -R ChaiMingKai/yuanzheng-cloud-swarm -f preset=s25_mega12 -f time_scale=standard -f cp_workers=4
```

### 2. Watch progress & download verified winners
```powershell
# List recent runs
gh run list -R ChaiMingKai/yuanzheng-cloud-swarm -L 5

# Watch live run
gh run watch <RUN_ID> -R ChaiMingKai/yuanzheng-cloud-swarm

# Download the combined leaderboard + top verified .txt routes
gh run download <RUN_ID> -R ChaiMingKai/yuanzheng-cloud-swarm -n "mega-swarm-winners-*" -D ./cloud_winners
```

## Presets
- `smoke_test`: 2 runners (`S26` + `S25 Lv1/Lv190`), finishes in ~3 min.
- `s26_top20`: 20 runners across all 14 top S26 macros/champions (`8-Gate NO-1510`, `7-Gate MST`, `OP45 DM`, `Carbon 7-Gate`, `64698`/`64695` cross-pollinations).
- `s25_mega12`: 12 runners across S25 Lv1 (`0-Buy`) and S25 Lv190 (`19,000`) via `finish_sweep` + OR-Tools CP-SAT `fourth.sweep` + Numba `alternating.sweep` + `global_sweep_lns` + `opening_frontier`.
- `both_s26_s25`: 12 S26 + 8 S25 runners in one wave.
- `custom_json`: pass any custom shard list via `-f custom_matrix='[...]'`.
