from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from config import build_player_bios_filename, resolve_data_file_path


def _empty_player_bios_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "person_id",
            "display_first_last",
            "first_name",
            "last_name",
            "player_slug",
            "birthdate",
            "height",
            "height_inches",
            "weight_lbs",
            "position",
            "school",
            "country",
            "from_year",
            "to_year",
            "first_gla_season",
            "last_gla_season",
            "gla_seasons",
            "gla_appearance_rows",
            "source",
            "fetch_status",
            "error",
            "fetched_at",
        ]
    )


def load_player_bios_frame(repo_dir: Optional[Path] = None) -> pd.DataFrame:
    filename = build_player_bios_filename()
    path = (
        resolve_data_file_path(filename, repo_dir=repo_dir)
        if repo_dir
        else resolve_data_file_path(filename)
    )
    if not path.exists():
        return _empty_player_bios_frame()

    frame = pd.read_csv(path)
    if "person_id" not in frame.columns:
        return _empty_player_bios_frame()

    frame = frame.copy()
    frame["person_id"] = pd.to_numeric(frame["person_id"], errors="coerce").astype("Int64")
    frame = frame[frame["person_id"].notna()].copy()
    frame["person_id"] = frame["person_id"].astype(int)
    frame = frame.drop_duplicates(subset=["person_id"], keep="last")
    return frame


def attach_player_bios(
    frame: pd.DataFrame,
    *,
    player_id_column: str = "player_id",
    repo_dir: Optional[Path] = None,
) -> pd.DataFrame:
    if player_id_column not in frame.columns:
        raise ValueError(f"Missing player id column: {player_id_column}")

    bios = load_player_bios_frame(repo_dir=repo_dir)
    out = frame.copy()
    out[player_id_column] = pd.to_numeric(out[player_id_column], errors="coerce").astype("Int64")

    if bios.empty:
        return out.merge(_empty_player_bios_frame(), left_on=player_id_column, right_on="person_id", how="left")

    return out.merge(bios, left_on=player_id_column, right_on="person_id", how="left")
