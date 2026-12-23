"""Install the published S23/S25 HD maps from the user's own GitHub repo.

No guessed imagery or re-rendering. Files must match pinned Git blob SHA,
byte size and 6820x5407 PNG dimensions before entering the viewer cache.

Uses the user's existing GitHub CLI authentication (gh auth login). The
download stays under LOCALAPPDATA rather than polluting any Git worktree.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SOURCE_REPO = "ChaiMingKai/naruto-hyrzol-dump"
SOURCE_REF = "resource-update-3.84.114-20260910"
EXPECTED_SIZE = (6820, 5407)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_MAP_DIR = ROOT / "artifacts" / "season_maps"


@dataclass(frozen=True)
class MapAsset:
    season: int
    map_id: int
    filename: str
    size: int
    blob_sha: str
    accepted_variants: tuple[tuple[int, str], ...] = ()
    github_blob_sha: str | None = None
    github_size: int | None = None

    @property
    def source_path(self) -> str:
        return (f"analysis/evidence/expedition_map_s{self.season}_reconstruction/"
                f"{self.filename}")


ASSETS = {
    23: MapAsset(
        23, 27, "Map27_HD_transparent.png", 11872163,
        "41aad43a6bc787ac78ba57b615d6a5184bb18b3e",
    ),
    25: MapAsset(
        25, 29, "Map29_HD_transparent.png", 11070558,
        "a2241de35cdbb928ec60a876982e61b60a68b05d",
        accepted_variants=((11055968, "c9d61a3408720813129e76d05ec980068d6e0610"),),
        github_blob_sha="c9d61a3408720813129e76d05ec980068d6e0610",
        github_size=11055968,
    ),
    26: MapAsset(
        26, 30, "Map30_HD_transparent.png", 12405420,
        "8db6272adbb3b056d50bd87dbf1794563df0bb56",
    ),
}


class MapInstallError(RuntimeError):
    """A published map cannot be acquired or does not match known provenance."""


def default_map_directory() -> Path:
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        return Path(local_appdata) / "yuanzheng-solver" / "season_maps"
    return Path.home() / ".cache" / "yuanzheng-solver" / "season_maps"


def offline_map_sources(asset: MapAsset) -> list[Path]:
    """Return local offline paths where a verified season basemap may reside."""
    evidence = f"expedition_map_s{asset.season}_reconstruction"
    candidates = [
        ROOT / "assets" / "maps" / asset.filename,
        ARTIFACTS_MAP_DIR / asset.filename,
        ROOT.parent / "naruto-hyrzol-dump" / "analysis" / "evidence" / evidence / asset.filename,
    ]
    env_dir = os.environ.get("YUANZHENG_SEASON_MAP_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir) / asset.filename)
    return candidates


def validate_source_map(raw: bytes, asset: MapAsset) -> None:
    variants = ((asset.size, asset.blob_sha), *asset.accepted_variants)
    expected_sizes = {sz for sz, _ in variants}
    if len(raw) not in expected_sizes:
        raise MapInstallError(
            f"S{asset.season}: wrong file size ({len(raw)} not in {sorted(expected_sizes)})"
        )
    if not raw.startswith(PNG_SIGNATURE) or raw[12:16] != b"IHDR":
        raise MapInstallError("Downloaded asset is not a PNG (check GitHub permissions)")
    dims = struct.unpack(">II", raw[16:24])
    if dims != EXPECTED_SIZE:
        raise MapInstallError(f"Incorrect PNG dimensions: {dims}")
    git_sha = hashlib.sha1(
        b"blob " + str(len(raw)).encode("ascii") + b"\x00" + raw
    ).hexdigest()
    if (len(raw), git_sha) not in variants:
        raise MapInstallError(
            f"S{asset.season}: Git blob SHA mismatch (unexpected source version)"
        )


def download_source_map(asset: MapAsset) -> bytes:
    """Fetch an immutable Git blob using stdlib HTTPS and private repo auth.

    Avoid gh api with Accept: raw for multi-megabyte PNG files; some Windows
    gh builds fail with "transform: short source buffer" when decompressing.

    The Git blobs endpoint returns JSON with base64 content. A pinned SHA and
    full blob hash protect against partial/cross-season data. Auth tokens are
    never printed, stored or passed through a command shell.
    """
    remote_sha = asset.github_blob_sha or asset.blob_sha
    remote_size = asset.github_size if asset.github_size is not None else asset.size
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        gh = shutil.which("gh")
        if gh is None:
            raise MapInstallError(
                "No authenticated GitHub CLI. Run gh auth login, or provide "
                "GH_TOKEN, or copy the official map PNG to artifacts/season_maps."
            )
        try:
            result = subprocess.run(
                [gh, "auth", "token"], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=20, check=False,
                env=dict(os.environ, GH_PROMPT_DISABLED="1"),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MapInstallError(f"Unable to get GitHub authentication: {exc}") from exc
        if result.returncode != 0:
            raise MapInstallError("GitHub CLI is not authenticated. Run gh auth login.")
        token = result.stdout.decode("utf-8", errors="replace").strip()
    if not token:
        raise MapInstallError("No GitHub access token found.")

    endpoint = (
        f"https://api.github.com/repos/{SOURCE_REPO}/git/blobs/{remote_sha}"
    )
    request = urllib.request.Request(
        endpoint,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "yuanzheng-solver-multiseason/1",
            "Accept-Encoding": "identity",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=150) as response:
            document = json.load(response)
    except urllib.error.HTTPError as exc:
        raise MapInstallError(
            f"GitHub returned HTTP {exc.code}. Check private repo permission."
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise MapInstallError(
            f"Private GitHub map download failed: {type(exc).__name__}"
        ) from exc

    if (not isinstance(document, dict)
            or document.get("sha") != remote_sha
            or document.get("size") != remote_size
            or document.get("encoding") != "base64"
            or not isinstance(document.get("content"), str)):
        raise MapInstallError("GitHub blob metadata does not match the pinned map")
    try:
        encoded = "".join(document["content"].split())
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MapInstallError("GitHub blob content is not valid base64") from exc
    validate_source_map(raw, asset)
    return raw

def install_map(
    season: int, directory: Path | str | None = None, *,
    replace: bool = False, downloader=None,
) -> Path:
    """Verify and atomically install a published HD image (offline-first, no gh required)."""
    if season not in ASSETS:
        raise ValueError("Only S23 and S25 have published source-map installers")
    asset = ASSETS[season]
    target_dir = Path(directory) if directory is not None else default_map_directory()
    target = target_dir / asset.filename
    if target.exists() and not replace:
        validate_source_map(target.read_bytes(), asset)
        return target
    payload: bytes | None = None
    if downloader is not None:
        payload = downloader(asset)
    else:
        for src in offline_map_sources(asset):
            if src.is_file():
                candidate = src.read_bytes()
                try:
                    validate_source_map(candidate, asset)
                except MapInstallError:
                    continue
                payload = candidate
                break
        if payload is None:
            payload = download_source_map(asset)
    validate_source_map(payload, asset)
    target_dir.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{asset.filename}.", suffix=".tmp",
            dir=target_dir, delete=False
        ) as file:
            staged = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        staged.replace(target)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install source-verified Map27/Map29 HD images"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--season", type=int, choices=tuple(ASSETS))
    group.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing local copy")
    args = parser.parse_args(argv)
    seasons = tuple(ASSETS) if args.all else (args.season,)
    for season in seasons:
        try:
            path = install_map(season, replace=args.force)
        except MapInstallError as exc:
            parser.exit(1, f"S{season}: {exc}\n")
        print(f"S{season} HD map: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
