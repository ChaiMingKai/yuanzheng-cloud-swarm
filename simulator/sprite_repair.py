"""Upgrade S23 and S25 basemaps to 100% native S24 lossless 3D terrain & sprite quality.

Both the 9 lossless 156x148 building/prop sprites (rows y=0..148) and the 8 lossless 156x172
3D hexagonal terrain pillar sprites (rows y=148..320) are stored in a single combined RGBA PNG
atlas at `assets/maps/s24_clean_sprites.png` (1404x320) so no secondary atlas file can ever be
omitted during packaging or syncing.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageStat

from rules_engine.geometry import HexLattice
from rules_engine.season_archive import ArchiveSeason

ROOT = Path(__file__).resolve().parent.parent
SPRITE_ATLAS_PATH = ROOT / "assets" / "maps" / "s24_clean_sprites.png"
REPAIR_CACHE_DIR = ROOT / "artifacts" / "basemap_cache"
REPAIR_VERSION = 6

SPRITE_KEYS = ("101", "203", "302", "303", "304", "305", "306", "901", "badge")
RX = 78
RY_TOP = 100
RY_BOT = 48
W_P = 2 * RX          # 156
H_P = RY_TOP + RY_BOT # 148
HEX_RX = 78
HEX_RY = 48
W_H = 2 * HEX_RX      # 156
H_H = 2 * HEX_RY      # 96
H_PILLAR = 172
SUNKEN_SHIFT_Y = 33
BACKGROUND_RGB = (18, 20, 26)


def load_clean_sprites(atlas_path: Path | None = None) -> dict[str, Image.Image]:
    """Load the 9 lossless S24 RGBA building/prop sprites from y=0..148 of s24_clean_sprites.png."""
    path = SPRITE_ATLAS_PATH if atlas_path is None else Path(atlas_path)
    if not path.is_file():
        return {}
    atlas = Image.open(path).convert("RGBA")
    sprites: dict[str, Image.Image] = {}
    for idx, key in enumerate(SPRITE_KEYS):
        x0 = idx * W_P
        sprites[key] = atlas.crop((x0, 0, x0 + W_P, H_P))
    return sprites


def load_clean_pillars(atlas_path: Path | None = None) -> dict[int, Image.Image]:
    """Load the 8 lossless S24 RGBA 156x172 3D hexagonal terrain pillar sprites from y=148..320 of s24_clean_sprites.png."""
    path = SPRITE_ATLAS_PATH if atlas_path is None else Path(atlas_path)
    if not path.is_file():
        return {}
    atlas = Image.open(path).convert("RGBA")
    if atlas.height < H_P + H_PILLAR:
        return {}
    pillars: dict[int, Image.Image] = {}
    for app in range(1, 9):
        x0 = (app - 1) * W_P
        pillars[app] = atlas.crop((x0, H_P, x0 + W_P, H_P + H_PILLAR))
    return pillars


def _tile_sprite_key(tile) -> str | None:
    if tile.type == 201:
        return "badge" if tile.badge_id else None
    key = str(tile.type)
    return key if key in SPRITE_KEYS else None


def _sample_tile_median_rgb(
    flat: Image.Image,
    cx: float,
    cy: float,
    mask: Image.Image,
) -> tuple[float, float, float] | None:
    W, H = flat.size
    x1, y1 = int(round(cx - HEX_RX)), int(round(cy - HEX_RY))
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(W, x1 + W_H), min(H, y1 + H_H)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    sub_img = flat.crop((ix1, iy1, ix2, iy2))
    sub_msk = mask.crop((ix1 - x1, iy1 - y1, ix2 - x1, iy2 - y1))
    st = ImageStat.Stat(sub_img, mask=sub_msk)
    if st.count[0] < 12:
        st = ImageStat.Stat(sub_img)
        if st.count[0] == 0:
            return None
    return tuple(float(v) for v in st.median[:3])


def repair_archive_basemap(
    flat: Image.Image,
    archive: ArchiveSeason,
    *,
    use_cache: bool = True,
    atlas_path: Path | None = None,
) -> Image.Image:
    """Reconstruct S23 and S25 basemaps at 100% S24 lossless 3D terrain + building sprite quality."""
    if use_cache:
        REPAIR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = REPAIR_CACHE_DIR / f"s{archive.season_id}_map{archive.map_id}_repaired_v{REPAIR_VERSION}.png"
        if cache_file.is_file():
            try:
                cached = Image.open(cache_file).convert("RGB")
                if cached.size == flat.size:
                    return cached
            except OSError:
                pass

    sprites = load_clean_sprites(atlas_path)
    pillars = load_clean_pillars(atlas_path)
    if not sprites or not pillars:
        return flat

    reg = archive.map
    lat = HexLattice(
        x0=float(reg["x0"]),
        y0=float(reg["y0"]),
        dx=float(reg["dx"]),
        dy=float(reg["dy"]),
        stagger=float(reg["stagger"]),
    )
    sunken = (archive.season_id == 25)

    sample_hex = Image.new("L", (W_H, H_H), 0)
    ImageDraw.Draw(sample_hex).polygon(
        [(HEX_RX + dx, HEX_RY + dy) for dx, dy in lat.polygon_at(0.0, 0.0, shrink=0.72)],
        fill=255,
    )

    north_of_tall_mask = Image.new("L", (W_H, H_H), 0)
    ImageDraw.Draw(north_of_tall_mask).rectangle((24, 10, 132, 34), fill=255)
    north_of_tall_mask = ImageChops.darker(sample_hex, north_of_tall_mask)

    upper_box = Image.new("L", (W_H, H_H), 0)
    ImageDraw.Draw(upper_box).rectangle((18, 8, 138, 44), fill=255)
    upper_wing_mask = ImageChops.darker(sample_hex, upper_box)

    pillar_rgb: dict[int, tuple[float, float, float]] = {}
    for app, p_img in pillars.items():
        top_crop = p_img.crop((0, 0, W_H, H_H)).convert("RGB")
        pillar_rgb[app] = tuple(float(v) for v in ImageStat.Stat(top_crop, mask=sample_hex).median[:3])

    y_off = (RY_TOP - HEX_RY) - (SUNKEN_SHIFT_Y if sunken else 0)
    clear_masks: dict[str, Image.Image] = {"201": sample_hex}
    for k, sp in sprites.items():
        alpha = sp.getchannel("A").crop((0, y_off, W_P, y_off + H_H))
        inv = alpha.point(lambda a: 255 if a <= 5 else 0)
        cm = ImageChops.darker(upper_wing_mask, inv)
        if ImageStat.Stat(cm).sum[0] < 255 * 20:
            cm = ImageChops.darker(sample_hex, inv)
        if ImageStat.Stat(cm).sum[0] < 255 * 10:
            cm = sample_hex
        clear_masks[k] = cm

    W, H = flat.size
    tiles = archive.tiles
    tile_app: dict[int, int] = {}
    special_tids: list[tuple[int, str]] = []

    def _has_tall_sprite(tid: int) -> bool:
        if tid not in tiles:
            return False
        return tiles[tid].type in (101, 203, 302, 303, 304, 306)

    # 1a. Classify all plain 201 and 202 tiles into S24 biomes (1..8)
    for tid, t in tiles.items():
        cx, cy = lat.centre(tid)
        if t.type == 202:
            rgb = _sample_tile_median_rgb(flat, cx, cy, sample_hex)
            if rgb is None:
                tile_app[tid] = 6
            else:
                d6 = sum((rgb[i] - pillar_rgb[6][i]) ** 2 for i in range(3))
                d7 = sum((rgb[i] - pillar_rgb[7][i]) ** 2 for i in range(3))
                tile_app[tid] = 6 if d6 <= d7 else 7
            continue
        key = _tile_sprite_key(t) or "201"
        if key != "201":
            special_tids.append((tid, key))
            continue
        msk = north_of_tall_mask if _has_tall_sprite(tid + 100) else sample_hex
        rgb = _sample_tile_median_rgb(flat, cx, cy, msk)
        if rgb is None:
            special_tids.append((tid, "201"))
        else:
            tile_app[tid] = min(
                (1, 2, 3, 4, 5, 8),
                key=lambda a: sum((rgb[i] - pillar_rgb[a][i]) ** 2 for i in range(3)),
            )

    # 1b. Classify special building tiles constrained to neighbor biomes
    for _pass in range(3):
        for tid, key in special_tids:
            nbs = [
                tile_app[n]
                for n in archive.normal_neighbors(tid)
                if n in tile_app and tile_app[n] not in (6, 7)
            ]
            cand_apps = sorted(set(nbs)) if nbs else [1, 2, 3, 4, 5, 8]
            if len(cand_apps) == 1:
                tile_app[tid] = cand_apps[0]
                continue
            if key == "badge" and not sunken:
                tile_app[tid] = max(set(nbs), key=nbs.count)
                continue
            cx, cy = lat.centre(tid)
            cm = clear_masks.get(key, sample_hex)
            rgb = _sample_tile_median_rgb(flat, cx, cy, cm)
            if rgb is None:
                tile_app[tid] = max(set(nbs), key=nbs.count) if nbs else 3
                continue

            def _score_app(a: int) -> float:
                d2 = sum((rgb[i] - pillar_rgb[a][i]) ** 2 for i in range(3))
                nb_count = sum(1 for na in nbs if na == a)
                return d2 - nb_count * 120.0

            tile_app[tid] = min(cand_apps, key=_score_app)

    # 2. Pass 1: Render all 3D hexagonal terrain pillars (with 3D cliff bases) in back-to-front painter's order
    out = Image.new("RGB", (W, H), BACKGROUND_RGB)
    painter_order = sorted(
        tiles.values(),
        key=lambda t: (lat.centre(t.tile_id)[1], lat.centre(t.tile_id)[0]),
    )
    for t in painter_order:
        p_img = pillars[tile_app.get(t.tile_id, 3)]
        cx, cy = lat.centre(t.tile_id)
        px1 = int(round(cx - HEX_RX))
        py1 = int(round(cy - HEX_RY))
        px2, py2 = px1 + W_P, py1 + H_PILLAR
        ix1, iy1 = max(0, px1), max(0, py1)
        ix2, iy2 = min(W, px2), min(H, py2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if ix1 == px1 and iy1 == py1 and ix2 == px2 and iy2 == py2:
            out.paste(p_img, (px1, py1), p_img)
        else:
            sub = p_img.crop((ix1 - px1, iy1 - py1, ix2 - px1, iy2 - py1))
            out.paste(sub, (ix1, iy1), sub)

    # 3. Pass 2: Render all lossless S24 building/prop sprites in back-to-front painter's order
    for t in painter_order:
        key = _tile_sprite_key(t)
        if key is None or key not in sprites:
            continue
        sp = sprites[key]
        cx, cy = lat.centre(t.tile_id)
        sx1 = int(round(cx - RX))
        sy1 = int(round(cy - RY_TOP))
        sx2, sy2 = sx1 + W_P, sy1 + H_P
        ix1, iy1 = max(0, sx1), max(0, sy1)
        ix2, iy2 = min(W, sx2), min(H, sy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if ix1 == sx1 and iy1 == sy1 and ix2 == sx2 and iy2 == sy2:
            out.paste(sp, (sx1, sy1), sp)
        else:
            sub = sp.crop((ix1 - sx1, iy1 - sy1, ix2 - sx1, iy2 - sy1))
            out.paste(sub, (ix1, iy1), sub)

    if use_cache:
        try:
            cache_file = REPAIR_CACHE_DIR / f"s{archive.season_id}_map{archive.map_id}_repaired_v{REPAIR_VERSION}.png"
            out.save(cache_file)
        except OSError:
            pass
    return out
