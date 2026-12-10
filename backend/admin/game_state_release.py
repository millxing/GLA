"""Publish game-state files to the GitHub Release in the data repo.

The website reads two files for each season and phase:
    PBPdata/game_states/<phase>/<season>/_states_<season>_<phase>.parquet
    PBPdata/game_states/<phase>/<season>/_timeline_metrics_<season>_<phase>.json

Since 2026-12-10 these files are GitHub Release files (repo millxing/NBA_Data,
tag "game-states"), not git files. A release keeps only one copy of each file,
so updates do not make the git history larger.

This module uploads a local file only when its SHA-256 differs from the release
file. To replace a file, it uploads the new file under a temporary name, deletes
the old file, and renames the new file. The website then has no file for less
than a second, and an upload failure leaves the old file in place.

It uses the GitHub CLI (`gh`), which must be logged in.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from config import PBP_GAME_STATES_RELEASE_REPO, PBP_GAME_STATES_RELEASE_TAG

PHASES = ("regular", "playoffs")
RELEASE_FILE_TEMPLATES = (
    "_states_{season}_{phase}.parquet",
    "_timeline_metrics_{season}_{phase}.json",
)
UPLOAD_SUFFIX = ".uploading"
RELEASE_TITLE = "Game states (website data)"
RELEASE_NOTES = (
    "Game-state parquet and timeline-metrics files for the Extra Pass Analytics "
    "website (one file per season and phase). The nightly update replaces changed "
    "files. They are not in the git history, to keep the repo small. Managed by "
    "GLA backend/admin/cli.py publish-game-states."
)

GhRunner = Callable[[list[str]], str]


def _find_gh() -> str:
    for candidate in (shutil.which("gh"), "/opt/homebrew/bin/gh", "/usr/local/bin/gh"):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("GitHub CLI 'gh' not found. Install it and run 'gh auth login'.")


READ_RETRY_DELAYS_SECONDS = (5, 20, 60)


def _is_read_only(args: list[str]) -> bool:
    return bool(args) and args[0] == "api" and "-X" not in args


def run_gh(args: list[str], sleep: Callable[[float], None] = time.sleep) -> str:
    """Run gh. Read-only API calls are tried again after a failure (GitHub
    sometimes answers HTTP 502/504). A 404 is not tried again."""
    delays = READ_RETRY_DELAYS_SECONDS if _is_read_only(args) else ()
    for attempt in range(len(delays) + 1):
        result = subprocess.run([_find_gh(), *args], text=True, capture_output=True)
        if result.returncode == 0:
            return result.stdout
        message = result.stderr.strip() or result.stdout.strip()
        if attempt == len(delays) or "404" in message or "Not Found" in message:
            raise RuntimeError(f"gh {' '.join(args[:3])} failed: {message}")
        print(f"[release] gh request failed, trying again in {delays[attempt]} s: {message[:200]}")
        sleep(delays[attempt])
    raise AssertionError("unreachable")


def sha256_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def release_files(
    repo_dir: Path,
    seasons: Optional[Iterable[str]] = None,
    phases: Iterable[str] = PHASES,
) -> tuple[list[Path], list[str]]:
    """Return (files to publish, missing file descriptions).

    With seasons=None, every season folder that exists is used, and a season
    folder without the files is not an error. With named seasons, a missing
    file is reported, so the nightly update fails loudly.
    """
    root = Path(repo_dir) / "PBPdata" / "game_states"
    files: list[Path] = []
    missing: list[str] = []
    for phase in phases:
        if seasons is None:
            phase_dir = root / phase
            season_list = sorted(p.name for p in phase_dir.iterdir() if p.is_dir()) if phase_dir.exists() else []
        else:
            season_list = list(seasons)
        for season in season_list:
            season_dir = root / phase / season
            for template in RELEASE_FILE_TEMPLATES:
                path = season_dir / template.format(season=season, phase=phase)
                if path.is_file():
                    files.append(path)
                elif seasons is not None:
                    missing.append(str(path))
    return files, missing


class GameStateRelease:
    def __init__(
        self,
        repo: str = PBP_GAME_STATES_RELEASE_REPO,
        tag: str = PBP_GAME_STATES_RELEASE_TAG,
        gh: GhRunner = run_gh,
    ):
        self.repo = repo
        self.tag = tag
        self.gh = gh
        self.release_id: Optional[int] = None

    def _api_json(self, args: list[str]) -> Any:
        return json.loads(self.gh(["api", *args]) or "null")

    def ensure_release(self, create: bool) -> bool:
        try:
            release = self._api_json([f"repos/{self.repo}/releases/tags/{self.tag}"])
        except RuntimeError as e:
            if "Not Found" not in str(e) and "404" not in str(e):
                raise
            if not create:
                return False
            print(f"[release] Creating release {self.tag} in {self.repo}")
            self.gh([
                "release", "create", self.tag, "-R", self.repo, "--target", "main",
                "--title", RELEASE_TITLE, "--notes", RELEASE_NOTES, "--latest=false",
            ])
            release = self._api_json([f"repos/{self.repo}/releases/tags/{self.tag}"])
        self.release_id = int(release["id"])
        return True

    def list_assets(self) -> dict[str, dict[str, Any]]:
        if self.release_id is None:
            raise RuntimeError("ensure_release() must run first")
        pages = self._api_json([
            "--paginate", "--slurp", f"repos/{self.repo}/releases/{self.release_id}/assets?per_page=100",
        ]) or []
        assets: dict[str, dict[str, Any]] = {}
        for page in pages:
            for asset in page:
                assets[asset["name"]] = asset
        return assets

    def delete_asset(self, asset_id: int) -> None:
        self.gh(["api", "-X", "DELETE", f"repos/{self.repo}/releases/assets/{asset_id}"])

    def rename_asset(self, asset_id: int, name: str) -> None:
        self.gh(["api", "-X", "PATCH", f"repos/{self.repo}/releases/assets/{asset_id}", "-f", f"name={name}"])

    def upload(self, path: Path) -> None:
        self.gh(["release", "upload", self.tag, "-R", self.repo, str(path)])

    def replace_file(self, path: Path, old_asset_id: Optional[int], tmp_dir: Path) -> None:
        tmp_name = path.name + UPLOAD_SUFFIX
        tmp_path = tmp_dir / tmp_name
        shutil.copyfile(path, tmp_path)
        try:
            self.upload(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        new_asset = self.list_assets().get(tmp_name)
        if new_asset is None:
            raise RuntimeError(f"Uploaded file {tmp_name} not found in release {self.tag}")
        if old_asset_id is not None:
            self.delete_asset(old_asset_id)
        self.rename_asset(int(new_asset["id"]), path.name)


def publish_game_states(
    repo_dir: Path,
    seasons: Optional[list[str]] = None,
    phases: Iterable[str] = PHASES,
    dry_run: bool = False,
    release: Optional[GameStateRelease] = None,
) -> int:
    """Upload changed game-state files to the release, then verify them. Returns an exit code."""
    release = release or GameStateRelease()
    files, missing = release_files(repo_dir, seasons=seasons, phases=phases)
    if missing:
        for item in missing:
            print(f"[error] Missing game-state file: {item}")
        return 1
    if not files:
        print("[release] No game-state files found")
        return 1

    if not release.ensure_release(create=not dry_run):
        print(f"[release] DRY RUN: release {release.tag} does not exist; all {len(files)} files would be uploaded")
        return 0

    assets = release.list_assets()
    if not dry_run:
        for name, asset in assets.items():
            if name.endswith(UPLOAD_SUFFIX):
                print(f"[release] Deleting leftover temporary file {name}")
                release.delete_asset(int(asset["id"]))

    digests = {path: sha256_digest(path) for path in files}
    changed = [p for p in files if assets.get(p.name, {}).get("digest") != digests[p]]
    print(f"[release] {len(files)} files checked; {len(changed)} to upload; {len(files) - len(changed)} unchanged")
    for path in changed:
        print(f"[release] {'Would upload' if dry_run else 'Uploading'} {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    if dry_run or not changed:
        return 0

    with tempfile.TemporaryDirectory(prefix="gla_release_") as tmp:
        for path in changed:
            old = assets.get(path.name)
            release.replace_file(path, int(old["id"]) if old else None, Path(tmp))

    final = release.list_assets()
    bad = [p.name for p in files if final.get(p.name, {}).get("digest") != digests[p]]
    if bad:
        print(f"[error] Release files do not match local files after upload: {', '.join(bad)}")
        return 1
    print(f"[release] Verified {len(files)} files in release {release.tag} (SHA-256 match)")
    return 0
