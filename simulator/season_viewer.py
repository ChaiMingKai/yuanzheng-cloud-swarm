"""Resolve published, season-specific HD maps for the ORIGINAL simulator UI.

This is a source-path helper only. The retired standalone ArchiveMapApp
has been removed; all seasons open simulator.app.App's existing interface.
"""
from __future__ import annotations

import os
from pathlib import Path

from rules_engine.season_archive import ArchiveSeason
from simulator.season_map_assets import default_map_directory

ROOT = Path(__file__).resolve().parent.parent
ANCHORFIX_MAP29_PATH = Path(
    "C:/Naruto-Dump/out/expedition-map-s25-anchorfix-20260911_144532/Map29_HD_ANCHORFIX.png"
)
SUPERSEDED_MAP29_SIZE = 11055968


def find_reference_image(season: ArchiveSeason) -> Path | None:
    """Use the vector map when a season has no registered HD image."""
    filename = season.map.get("reference_filename")
    if not filename:
        return None
    evidence = f"expedition_map_s{season.season_id}_reconstruction"
    local_dir_path = default_map_directory() / filename
    artifacts_path = ROOT / "artifacts" / "season_maps" / filename
    candidates = [
        ROOT / "assets" / "maps" / filename,
        local_dir_path,
        artifacts_path,
        ROOT.parent / "naruto-hyrzol-dump" / "analysis" / "evidence" / evidence / filename,
    ]
    if season.season_id == 25:
        candidates.insert(2, ANCHORFIX_MAP29_PATH)
        # Prefer artifacts/ or ANCHORFIX Map29 (11,070,558 B) over a stale
        # pre-anchorfix copy (11,055,968 B) in LOCALAPPDATA.
        if (
            local_dir_path.is_file()
            and local_dir_path.stat().st_size == SUPERSEDED_MAP29_SIZE
            and (artifacts_path.is_file() or ANCHORFIX_MAP29_PATH.is_file())
        ):
            candidates.remove(local_dir_path)
            candidates.append(local_dir_path)
    env_dir = os.environ.get("YUANZHENG_SEASON_MAP_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir) / filename)
    return next((p for p in candidates if p.is_file()), None)
