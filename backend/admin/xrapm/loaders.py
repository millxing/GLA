from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from admin.pbp_game_states import _build_pbp_path, _load_pbp_df, _normalize_game_id  # type: ignore
from config import (
    build_box_score_traditional_filename,
    build_data_filename,
    build_player_bios_filename,
    resolve_data_file_path,
)


def _read_csv(path: Path, *, dtype: Optional[dict[str, str]] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    return pd.read_csv(path, dtype=dtype, low_memory=False)


def _with_normalized_game_id(df: pd.DataFrame, column: str = "game_id") -> pd.DataFrame:
    d = df.copy()
    if column in d.columns:
        d[column] = d[column].map(_normalize_game_id)
    return d


def load_team_logs(repo_dir: Path, season: str) -> pd.DataFrame:
    path = resolve_data_file_path(build_data_filename("team_game_logs", season), repo_dir=repo_dir)
    return _with_normalized_game_id(_read_csv(path, dtype={"game_id": "string"}))


def load_advanced_box(repo_dir: Path, season: str) -> pd.DataFrame:
    path = resolve_data_file_path(build_data_filename("box_score_advanced", season), repo_dir=repo_dir)
    return _with_normalized_game_id(_read_csv(path, dtype={"game_id": "string"}))


def load_traditional_players(repo_dir: Path, season: str) -> pd.DataFrame:
    path = resolve_data_file_path(build_box_score_traditional_filename("players", season), repo_dir=repo_dir)
    return _with_normalized_game_id(_read_csv(path, dtype={"game_id": "string"}))


def load_traditional_teams(repo_dir: Path, season: str) -> pd.DataFrame:
    path = resolve_data_file_path(build_box_score_traditional_filename("teams", season), repo_dir=repo_dir)
    return _with_normalized_game_id(_read_csv(path, dtype={"game_id": "string"}))


def load_player_bios(repo_dir: Path) -> pd.DataFrame:
    path = resolve_data_file_path(build_player_bios_filename(), repo_dir=repo_dir)
    return _read_csv(path)


def load_pbp(repo_dir: Path, season: str, *, phase: str = "regular", source: str = "auto") -> tuple[pd.DataFrame, str, Path]:
    path, resolved_source = _build_pbp_path(repo_dir, season, phase, source=source)
    df = _load_pbp_df(path)
    if "game_id_norm" in df.columns:
        df = df.rename(columns={"game_id_norm": "_game_id_norm"})
    if "gameId" in df.columns:
        df["game_id"] = df["gameId"].map(_normalize_game_id)
    return df, resolved_source, path
