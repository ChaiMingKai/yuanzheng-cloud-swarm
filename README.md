# Yuanzheng Cloud Swarm (v5 Zero-Seed 20-Runner Engine)

Dedicated GitHub Actions compute repository (`ubuntu-latest`, 4 vCPUs × up to 20 concurrent shards = 80 vCPUs) executing the v5 zero-seed solver (`python -m solver solve`) and strict route aggregator (`python -m solver merge` + `double_verify_route_file`).

## Presets
- `smoke_test`: 2 runners (`S26_Lv1` + `S25_Lv190`, `--budget smoke`).
- `wave1_blitz_20`: 20-runner 7-minute blitz (`7×S26_Lv1` `0/7..6/7` + `7×S25_Lv1` `0/7..6/7` + `6×S25_Lv190` `0/6..5/6`, `--budget cloud --seconds 420`, `SOLVER_CP_WORKERS=4`).
- `all_seasons_20`: 20 runners across S23~S26 (`4×S26_Lv1`, `4×S25_Lv1`, `4×S25_Lv190`, `2×S24_Lv1`, `2×S24_Lv190`, `2×S23_Lv1`, `2×S23_Lv190`).
- `s26_lv1_20` / `s25_lv1_20` / `s25_lv190_20`: 20-shard (`0/20..19/20`) single-scenario deep waves.
- `s24_20` / `s23_20`: 10 Lv1 + 10 Lv190 shards (`0/10..9/10`).
- `custom_json`: custom JSON matrix array.
