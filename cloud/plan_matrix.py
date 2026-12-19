"""Generate GitHub Actions strategy.matrix JSON for S26 & S25 Mega Swarm presets."""
from __future__ import annotations

import argparse
import json
from typing import Any


SCALE_CFG = {
    "fast": {
        "zerg_preset": "fast",
        "zerg_circuit_s": 120,
        "polish_rounds": 1,
        "polish_circuit_s": 120,
        "s25_polish_s": 18,
        "s25_circuit_s": 90,
        "s25_lns_s": 120,
    },
    "standard": {
        "zerg_preset": "deep",
        "zerg_circuit_s": 240,
        "polish_rounds": 2,
        "polish_circuit_s": 240,
        "s25_polish_s": 28,
        "s25_circuit_s": 180,
        "s25_lns_s": 240,
    },
    "deep": {
        "zerg_preset": "ultra",
        "zerg_circuit_s": 360,
        "polish_rounds": 3,
        "polish_circuit_s": 340,
        "s25_polish_s": 40,
        "s25_circuit_s": 320,
        "s25_lns_s": 420,
    },
}

S26_TOP_MACROS = [
    ("wc64724_8g", "inputs/s26/WC_64724_8G_NO1510_C3800_24f_5310_A_D33.txt"),
    ("wc64723_8g", "inputs/s26/WC_64723_8G_NO1510_C3800_40f_5310_A_D33.txt"),
    ("wc64721_8g_c3850", "inputs/s26/WC_64721_8G_NO1510_C3850_no41_5310_A_D32.txt"),
    ("wc64720_8g_c3850", "inputs/s26/WC_64720_8G_NO1510_C3850_4137_5310_A_D32.txt"),
    ("m64716_op45_dm", "inputs/s26/M_64716_OP45_DM_h0_m0_l1.txt"),
    ("m64715_op45_dm", "inputs/s26/M_64715_OP45_DM_h0_m0_l0.txt"),
    ("m64712_op45_c3850", "inputs/s26/M_64712_OP45_DM_h7_m0_l0.txt"),
    ("m7g_64697_c3850", "inputs/s26/M_7G_64697_OP45_C3850_h7_e32.txt"),
    ("m7g_64699_mst", "inputs/s26/M_7G_64699_OP45_MST_l0_e32.txt"),
    ("m7g_64700_mst", "inputs/s26/M_7G_64700_OP45_MST_l1_e32.txt"),
    ("carbon_true7g", "inputs/s26/CARBON_TRUE7GATE_w1_619_n6_D32.txt"),
    ("carbon_7g_mst", "inputs/s26/CARBON_7GATE_MST_OP45_D33.txt"),
    ("xpol_64698", "inputs/s26/S26_64698_6f_ba19_m7g_64699_mst_l0_residue.txt"),
    ("xpol_64695", "inputs/s26/S26_64695_4f_xpol_64690_sniper_dispatch.txt"),
]

S25_LV190_OPENINGS = [
    ("s25_190_o01", "inputs/s25/lv190_01_lv190_allp_taxev_triple_sw0_c1_lowotm_bal.txt"),
    ("s25_190_o02", "inputs/s25/lv190_02_lv190_allp_taxev_triple_sw0_c1_lowotm_s1max.txt"),
    ("s25_190_o04", "inputs/s25/lv190_04_lv190_allp_taxev_triple_sw0_c2_fast_bal.txt"),
    ("s25_190_o06", "inputs/s25/lv190_06_lv190_allp_taxev_triple_sw0_te_2t_bank0_130_bal.txt"),
    ("s25_190_o08", "inputs/s25/lv190_08_lv190_allp_taxev_triple_sw0_te_3t_130_bal.txt"),
    ("s25_190_o10", "inputs/s25/lv190_10_lv190_allp_taxev_split_start_sw0_c0_lowotm_bal.txt"),
]


def s26_shard(
    name: str,
    runner: str,
    input_file: str,
    seeds: list[int],
    sc: dict[str, Any],
    cp_workers: int,
) -> dict[str, Any]:
    tasks = []
    for seed in seeds:
        if runner == "zerg_sweep":
            tasks.append({
                "kind": "s26_zerg",
                "tag": f"{name}_z_s{seed}",
                "input": input_file,
                "seed": seed,
                "preset": sc["zerg_preset"],
                "circuit_s": sc["zerg_circuit_s"],
            })
        else:
            tasks.append({
                "kind": "s26_polish",
                "tag": f"{name}_p_s{seed}",
                "input": input_file,
                "seed": seed,
                "rounds": sc["polish_rounds"],
                "circuit_s": sc["polish_circuit_s"],
            })
    return {
        "name": name,
        "season": 26,
        "cp_workers": cp_workers,
        "sub_parallel": 1 if cp_workers >= 4 else min(4, len(tasks)),
        "tasks": tasks,
    }


def build_smoke(cp_workers: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "smoke_s26_wc64724",
            "season": 26,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s26_zerg",
                "tag": "smoke_s26_wc64724",
                "input": "inputs/s26/WC_64724_8G_NO1510_C3800_24f_5310_A_D33.txt",
                "seed": 101,
                "preset": "smoke",
                "circuit_s": 25,
                "exchange_s": 10,
                "floating_s": 10,
                "roundtrip_s": 10,
                "terminal_s": 10,
                "finish_s": 5,
                "finish_attempts": 2,
            }],
        },
        {
            "name": "smoke_s25_lv1_and_lv190",
            "season": 25,
            "cp_workers": 1,
            "sub_parallel": 2,
            "tasks": [
                {
                    "kind": "s25_sweep",
                    "mode": "prefix_sweep",
                    "purchase_exp": 0,
                    "engine": "polish",
                    "tag": "smoke_s25_lv1",
                    "input": "inputs/s25/lv1_01_lv1_pure_sw0_pre_portal_mainland_bf.txt",
                    "seed": 11,
                    "polish_s": 8,
                    "circuit_s": 10,
                },
                {
                    "kind": "s25_sweep",
                    "mode": "prefix_sweep",
                    "purchase_exp": 19000,
                    "engine": "polish",
                    "tag": "smoke_s25_lv190",
                    "input": "inputs/s25/lv190_01_lv190_allp_taxev_triple_sw0_c1_lowotm_bal.txt",
                    "seed": 11,
                    "polish_s": 8,
                    "circuit_s": 10,
                },
            ],
        },
    ]


def build_s26_top20(sc: dict[str, Any], cp_workers: int) -> list[dict[str, Any]]:
    shards: list[dict[str, Any]] = []
    seeds_a = [1001, 2001] if cp_workers == 1 else [1001]
    seeds_b = [3001, 4001] if cp_workers == 1 else [3001]
    # 14 macros on zerg_sweep + top 6 macros ALSO on unshackled_polish = 20 shards (up to 40 parallel sweeps!)
    for idx, (name, path) in enumerate(S26_TOP_MACROS):
        shards.append(s26_shard(f"s26z_{name}", "zerg_sweep", path, [s + idx * 7 for s in seeds_a], sc, cp_workers))
    for idx, (name, path) in enumerate(S26_TOP_MACROS[:6]):
        shards.append(s26_shard(f"s26p_{name}", "unshackled_polish", path, [s + idx * 11 for s in seeds_b], sc, cp_workers))
    return shards[:20]


def build_s25_mega12(sc: dict[str, Any], cp_workers: int) -> list[dict[str, Any]]:
    shards: list[dict[str, Any]] = []
    # 6 S25 Lv190 shards (1 per diverse opening, running combo = polish + cpsat_circuit + cpsat_alt)
    for idx, (name, path) in enumerate(S25_LV190_OPENINGS):
        shards.append({
            "name": name,
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "prefix_sweep",
                "purchase_exp": 19000,
                "engine": "combo",
                "tag": name,
                "input": path,
                "seed": 500 + idx * 13,
                "polish_s": sc["s25_polish_s"],
                "circuit_s": sc["s25_circuit_s"],
            }],
        })
    # 6 S25 Lv1 (0-buy) shards: prefix sweeps + global LNS + opening frontier discovery
    shards.extend([
        {
            "name": "s25_lv1_open01_combo",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "prefix_sweep",
                "purchase_exp": 0,
                "engine": "combo",
                "tag": "s25_lv1_open01",
                "input": "inputs/s25/lv1_01_lv1_pure_sw0_pre_portal_mainland_bf.txt",
                "seed": 701,
                "polish_s": sc["s25_polish_s"],
                "circuit_s": sc["s25_circuit_s"],
            }],
        },
        {
            "name": "s25_lv1_open01_alt",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "prefix_sweep",
                "purchase_exp": 0,
                "engine": "cpsat_alt",
                "tag": "s25_lv1_open01_alt",
                "input": "inputs/s25/lv1_01_lv1_pure_sw0_pre_portal_mainland_bf.txt",
                "seed": 719,
                "polish_s": sc["s25_polish_s"],
                "circuit_s": sc["s25_circuit_s"],
            }],
        },
        {
            "name": "s25_lv1_lns_s1",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "global_lns",
                "purchase_exp": 0,
                "tag": "s25_lv1_lns_s1",
                "seed": 101,
                "time_budget": sc["s25_lns_s"],
            }],
        },
        {
            "name": "s25_lv1_lns_s2",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "global_lns",
                "purchase_exp": 0,
                "tag": "s25_lv1_lns_s2",
                "seed": 202,
                "time_budget": sc["s25_lns_s"],
            }],
        },
        {
            "name": "s25_lv190_lns_s1",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "global_lns",
                "purchase_exp": 19000,
                "tag": "s25_lv190_lns_s1",
                "seed": 303,
                "time_budget": sc["s25_lns_s"],
            }],
        },
        {
            "name": "s25_lv1_frontier",
            "season": 25,
            "cp_workers": cp_workers,
            "sub_parallel": 1,
            "tasks": [{
                "kind": "s25_sweep",
                "mode": "opening_frontier",
                "purchase_exp": 0,
                "tag": "s25_lv1_frontier",
                "seed": 404,
                "time_budget": min(180, sc["s25_lns_s"]),
                "polish_s": sc["s25_polish_s"],
                "circuit_s": sc["s25_circuit_s"],
            }],
        },
    ])
    return shards


def build_both_20(sc: dict[str, Any], cp_workers: int) -> list[dict[str, Any]]:
    s26 = build_s26_top20(sc, cp_workers)
    s25 = build_s25_mega12(sc, cp_workers)
    # 12 top S26 + 8 diverse S25 (4 Lv190 + 4 Lv1) = 20 parallel 4-vCPU runners (80 vCPUs!)
    s26_pick = s26[:8] + s26[12:16]  # 8 top macros + 2 live xpol + 2 unshackled polish
    s25_pick = [s25[0], s25[2], s25[3], s25[5], s25[6], s25[8], s25[10], s25[11]]
    return s26_pick[:12] + s25_pick[:8]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["smoke_test", "s26_top20", "s25_mega12", "both_s26_s25", "custom_json"], default="smoke_test")
    p.add_argument("--time-scale", choices=["fast", "standard", "deep"], default="standard")
    p.add_argument("--cp-workers", type=int, default=1)
    p.add_argument("--custom-matrix", type=str, default="")
    args = p.parse_args()

    sc = SCALE_CFG[args.time_scale]
    if args.preset == "custom_json":
        if not args.custom_matrix.strip():
            raise SystemExit("custom_matrix JSON is required when preset=custom_json")
        include = json.loads(args.custom_matrix)
        if not isinstance(include, list):
            raise SystemExit("custom_matrix must be a JSON array")
    elif args.preset == "smoke_test":
        include = build_smoke(args.cp_workers)
    elif args.preset == "s26_top20":
        include = build_s26_top20(sc, args.cp_workers)
    elif args.preset == "s25_mega12":
        include = build_s25_mega12(sc, args.cp_workers)
    else:
        include = build_both_20(sc, args.cp_workers)

    # Compact JSON for GitHub Actions matrix output
    print(json.dumps({"include": include}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
