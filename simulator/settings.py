"""Local UI preferences for the simulator window.  Nothing else.

What this file is
-----------------
A tiny JSON file remembering how the person likes their *window* set up --
today, which map overlays they want switched on when it opens.

What it is emphatically NOT
---------------------------
It is **not** `GameState`, **not** canonical game data, **not** solver state and
**not** validation evidence. Nothing here can change a number the rules engine
produces, and nothing here is ever read by `rules_engine/`, `solver/` or
`ManualSession`. A test asserts that: if a preference file could influence a
transition, then a route replayed on one machine would not be the route replayed
on another, and the whole validation harness would be worthless.

Because of that it is also entirely disposable. Delete it and the simulator opens
on its built-in defaults; corrupt it and the loader shrugs and does the same.
Every read is defensive on purpose -- a preferences file is the last thing that
should ever stop the application starting.

No new dependency: `json` and `pathlib`, both already in use everywhere.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

ROOT = Path(__file__).resolve().parent.parent

#: Simulator UI preferences live alongside runtime configuration, not game data.
DEFAULT_PATH = ROOT / "config" / "ui_settings.json"

SCHEMA_VERSION = 1


class UISettings:
    """Read/write the preferences file.  Every read tolerates a broken file."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PATH

    # ------------------------------------------------------------- raw io
    def load(self) -> dict:
        """The stored settings, or `{}` for missing / unreadable / wrong-shaped.

        Never raises. A preferences file that has been hand-edited into invalid
        JSON, or written by a future version with a shape this build does not
        understand, must cost the user their preferences -- not their session.
        """
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def save(self, data: Mapping) -> Path:
        """Write atomically, so an interrupted save cannot truncate the file."""
        payload = {"schema_version": SCHEMA_VERSION, **dict(data)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    # ------------------------------------------------------------- layers
    def has_layer_preference(self) -> bool:
        """Has the user ever pressed 保存当前图层为默认?"""
        return isinstance(self.load().get("layers"), dict)

    def layers(self, known: Iterable[str], fallback: Iterable[str]) -> dict[str, bool]:
        """Which overlays to open with, for exactly the layers this build has.

        `known` is every layer id in this version; `fallback` is the built-in
        recommendation used where the file has nothing to say.

        Two directions of version skew, both handled without complaint:

        * a layer the file does not mention -- because this build ADDED it --
          takes its built-in default. The user's other choices are untouched, so
          upgrading never silently resets the panel.
        * a layer the file mentions that this build no longer has is dropped.

        The result is always keyed by `known`, so the caller can trust it to
        cover every var it owns and nothing else.
        """
        stored = self.load().get("layers")
        stored = stored if isinstance(stored, dict) else {}
        fallback = set(fallback)
        out: dict[str, bool] = {}
        for key in known:
            value = stored.get(key)
            out[key] = bool(value) if isinstance(value, bool) else key in fallback
        return out

    def save_layers(self, visibility: Mapping[str, bool]) -> Path:
        """Persist exactly what is on screen now, ids and booleans only."""
        data = self.load()
        data["layers"] = {str(k): bool(v) for k, v in visibility.items()}
        return self.save(data)

    def clear_layers(self) -> None:
        """Forget the saved layer preference; the built-in default returns."""
        data = self.load()
        if "layers" in data:
            del data["layers"]
            self.save(data)
