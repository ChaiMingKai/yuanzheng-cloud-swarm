"""Multi-season archive data, offline HD maps, and modular simulator verification."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from rules_engine import load_season_expedition_data
from rules_engine.season_archive import load_archive
from simulator.app import App
from simulator.basemap import resolve_reference_map
from simulator.route_panel import discover_routes, replay_txt_route
from simulator.season_integrated import SameSimulatorArchiveApp
from simulator.season_map_assets import ASSETS, offline_map_sources

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("season_id,expected_days", [(23, 90), (24, 90), (25, 97)])
def test_multiseason_data_and_hd_maps_present_offline(season_id, expected_days):
    d = load_season_expedition_data(season_id)
    assert int(d.season["duration_days"]) == expected_days
    if season_id == 24:
        assert resolve_reference_map(ROOT).is_file()
    else:
        arch = load_archive(season_id)
        assert arch.season_id == season_id
        assert any(p.is_file() for p in offline_map_sources(ASSETS[season_id]))


@pytest.mark.parametrize("season_id", [23, 24])
def test_discover_routes_finds_curated_pairs(season_id):
    items = discover_routes(season_id=season_id)
    assert len(items) >= 2
    for _label, path in items:
        assert path.is_file()


def test_discover_routes_handles_s25_without_bundled_routes():
    items = discover_routes(season_id=25)
    for _label, path in items:
        assert path.is_file()


def test_simulator_s24_app_route_compare_and_manual_sim(tmp_path, monkeypatch):
    monkeypatch.setattr("simulator.manual_panel.messagebox.askokcancel", lambda *_a, **_k: True)
    settings_path = tmp_path / "ui_settings.json"
    app = App(settings_path=settings_path)
    try:
        app.withdraw()
        app.update_idletasks()
        files = app._route_files()
        assert len(files) >= 2

        # Route playback & comparison
        app.mode.set("求解路线")
        app._on_mode()
        assert app.route is not None and app.player is not None
        assert app.route.best_rank_exp == 67112
        app._route_next()
        assert app.player.index == 1
        app.route_day_var.set("10")
        app._route_goto_day()
        app.route_compare_a_var.set(files[0])
        app.route_compare_b_var.set(files[1])
        app._route_compare()
        assert "EXP" in app.tabs["compare"].get("1.0", "end")

        # Manual mode + collapsible neutrality
        app.mode.set("手动模拟")
        app._on_mode()
        app._manual_start()
        assert app.session is not None
        before_state = app.session.state
        for sec in app.sections.values():
            sec.toggle()
            sec.toggle()
        assert app.session.state == before_state

        start_tile = app.session.state.teams[0].tile_id
        nb = app.data.tiles[start_tile].normal_neighbors_walkable[0]
        app.select(nb)
        app._manual_end_day()
        assert app.session.state.day == 2
        app._manual_undo()
        assert app.session.state.day == 1
    finally:
        app.destroy()


@pytest.mark.parametrize("season_id,expected_top", [(23, 67325), (25, None)])
def test_simulator_archive_seasons_launch_with_offline_maps(tmp_path, season_id, expected_top):
    app = SameSimulatorArchiveApp(season_id, settings_path=tmp_path / "ui_settings.json")
    try:
        app.withdraw()
        app.update_idletasks()
        assert app.basemap.has_image, f"S{season_id} HD map failed to load from assets/maps/"
        app.mode.set("求解路线")
        app._on_mode()
        if expected_top is not None:
            assert app.route is not None and app.route.best_rank_exp == expected_top
    finally:
        app.destroy()


def test_replay_txt_route_helper_matches_curated_s24():
    res, eng, states = replay_txt_route(ROOT / "routes" / "S24_Lv190_67112.txt")
    assert res.best_rank_exp == 67112
    assert len(states) == len(res.actions) + 1
    assert eng.season_days == 90


def test_simulator_cli_help():
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "simulator", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--season" in proc.stdout
    assert "--route" in proc.stdout
