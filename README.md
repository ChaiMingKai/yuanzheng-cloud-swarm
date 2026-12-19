# Yuanzheng Cloud Swarm (80-vCPU S25 Mega-Swarm Engine)

Dedicated GitHub Actions compute repository (`ubuntu-latest`, 4 vCPUs × 20 concurrent shards = 80 vCPUs) executing the S25 warm-start + crossover LNS solver (`python -m solver solve`) and strict dual-verifier aggregator (`python -m solver merge` + `double_verify_route_file`).

## Presets
- `s25_mega_20`: 20-runner S25 mega-wave (`10×S25_Lv1` + `10×S25_Lv190`, `start_grid=5442`, `starting_food=6800`, `playable_days=97`, `SOLVER_CP_WORKERS=4`, warm-start champion + elite crossover pool + fresh/hybrid explorers).
- `s25_lv1_20` / `s25_lv190_20`: 20-shard single-track S25 deep waves.
- `smoke_test`: 2 runners (`S25_Lv1` + `S25_Lv190`, `--budget smoke`).
- `custom_json`: custom JSON matrix array.
