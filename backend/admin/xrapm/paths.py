from __future__ import annotations

from pathlib import Path
from typing import Optional


DEFAULT_MODEL_DIRNAME = "xrapm"


def output_root(repo_dir: Path, output_root_override: Optional[str] = None) -> Path:
    if output_root_override:
        return Path(output_root_override).expanduser().resolve()
    return Path(repo_dir) / "models" / DEFAULT_MODEL_DIRNAME


def intermediate_path(
    repo_dir: Path,
    stage: str,
    season: str,
    *,
    phase: str = "regular",
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "intermediate" / stage / phase / f"{season}.parquet"


def artifact_path(
    repo_dir: Path,
    name: str,
    season: str,
    *,
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "artifacts" / f"{name}_{season}.json"


def report_path(
    repo_dir: Path,
    name: str,
    *,
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "reports" / name


def player_outputs_path(
    repo_dir: Path,
    *,
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "outputs" / "xrapm_player_seasons.parquet"


def rolling_outputs_path(
    repo_dir: Path,
    *,
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "outputs" / "xrapm_rolling_player_snapshots.parquet"


def game_predictions_path(
    repo_dir: Path,
    season: str,
    *,
    output_root_override: Optional[str] = None,
) -> Path:
    return output_root(repo_dir, output_root_override) / "outputs" / f"xrapm_game_predictions_{season}.parquet"


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
