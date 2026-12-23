"""Zoomable access to the high-resolution S24 reference map.

The reference PNG is 6820x5407 with alpha.  Rendering it directly on every
redraw is too slow, so we build a small mip pyramid once and crop/resize from
the closest level.  The base image is never modified on disk;
the pyramid is cached under artifacts/.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
# Runtime artwork is independent of the multi-GB source extraction snapshot.
# During migration, an existing raw/reference map is still supported.
REFERENCE = ROOT / "assets" / "maps" / "Map28_HD_transparent.png"
LEGACY_REFERENCE = ROOT / "raw" / "reference" / "Map28_HD_transparent.png"
CACHE = ROOT / "artifacts" / "basemap_cache"

def resolve_reference_map(root: Path | None = None) -> Path:
    """Find the real S24 artwork; never substitute a cached or invented map."""
    base = ROOT if root is None else Path(root)
    preferred = base / "assets" / "maps" / "Map28_HD_transparent.png"
    legacy = base / "raw" / "reference" / "Map28_HD_transparent.png"
    if preferred.is_file():
        return preferred
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(
        "S24 map artwork missing. Restore assets/maps/Map28_HD_transparent.png "
        "from raw/reference/Map28_HD_transparent.png before opening the simulator."
    )

BACKGROUND = (18, 20, 26)
LEVELS = (1, 2, 4, 8, 16)


class BaseMap:
    """Mip pyramid over the reference render.

    Each level stores its EXACT world->level scale rather than assuming 1/div.
    `w // div` truncates, so a level is not exactly 1/div of the original
    (5407 // 16 = 337, not 337.94); assuming the ideal ratio drifted the base
    map against the overlays by up to 15 px at the far edge.
    """

    def __init__(self, on_progress=None):
        # Check for the actual source before accepting any existing render cache.
        self.reference = resolve_reference_map()
        self.levels: dict[int, Image.Image] = {}
        self.ratio: dict[int, tuple[float, float]] = {}
        CACHE.mkdir(parents=True, exist_ok=True)
        for i, div in enumerate(LEVELS):
            if on_progress:
                on_progress(f"载入底图 1/{div} ...", i / len(LEVELS))
            self.levels[div] = self._level(div)
        self.width, self.height = self.levels[1].size
        for div, img in self.levels.items():
            self.ratio[div] = (self.width / img.width, self.height / img.height)

    def _level(self, div: int) -> Image.Image:
        cached = CACHE / f"map28_div{div}.png"
        if cached.exists():
            return Image.open(cached).convert("RGB")
        src = Image.open(self.reference).convert("RGBA")
        flat = Image.new("RGB", src.size, BACKGROUND)
        flat.paste(src, (0, 0), src)
        if div != 1:
            flat = flat.resize((src.width // div, src.height // div), Image.LANCZOS)
        flat.save(cached)
        return flat

    def render(self, cx: float, cy: float, scale: float, out_w: int, out_h: int) -> Image.Image:
        """Render the world rect centred on (cx, cy) at `scale` into out_w x out_h."""
        world_w = out_w / scale
        world_h = out_h / scale
        left = cx - world_w / 2
        top = cy - world_h / 2

        div = 1
        for d in LEVELS:
            if scale <= 1.0 / d:
                div = d
        lvl = self.levels[div]
        lw, lh = lvl.size
        sx, sy = self.ratio[div]          # exact world pixels per level pixel
        l = left / sx
        t = top / sy
        r = (left + world_w) / sx
        b = (top + world_h) / sy

        canvas = Image.new("RGB", (out_w, out_h), BACKGROUND)
        il, it = max(0, math.floor(l)), max(0, math.floor(t))
        ir, ib = min(lw, math.ceil(r)), min(lh, math.ceil(b))
        if ir <= il or ib <= it:
            return canvas
        crop = lvl.crop((il, it, ir, ib))
        eff_x = scale * sx
        eff_y = scale * sy
        new_w = max(1, int(round(crop.width * eff_x)))
        new_h = max(1, int(round(crop.height * eff_y)))
        resample = Image.NEAREST if eff_x > 2 else Image.BILINEAR
        crop = crop.resize((new_w, new_h), resample)
        px = int(round((il * sx - left) * scale))
        py = int(round((it * sy - top) * scale))
        canvas.paste(crop, (px, py))
        return canvas
