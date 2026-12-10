from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse


def _iter_player_ids(row: Any) -> list[int]:
    if row is None:
        return []
    if isinstance(row, float) and np.isnan(row):
        return []
    if isinstance(row, np.ndarray):
        return [int(v) for v in row.tolist()]
    if isinstance(row, (list, tuple, set)):
        return [int(v) for v in row]
    return []


def _valid_lineup_rows(frame: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    if "scoring_valid" in frame:
        frame = frame[frame["scoring_valid"].fillna(False)].copy()
    def valid(row: pd.Series) -> bool:
        first, second = _iter_player_ids(row.get(home)), _iter_player_ids(row.get(away))
        flag = row.get("valid_lineup", True)
        return (not pd.isna(flag) and bool(flag) and len(first) == len(set(first)) == 5
                and len(second) == len(set(second)) == 5
                and min(first + second) > 0 and not set(first) & set(second))
    return frame[frame.apply(valid, axis=1)].copy()


def _players_from_rows(rows: Iterable[Iterable[int]]) -> set[int]:
    players: set[int] = set()
    for row in rows:
        for player_id in _iter_player_ids(row):
            pid = int(player_id)
            if pid > 0:
                players.add(pid)
    return players


def player_index_from_stints(stints: pd.DataFrame) -> dict[int, int]:
    players = _players_from_rows(stints.get("home_players", [])) | _players_from_rows(stints.get("away_players", []))
    return {player_id: idx for idx, player_id in enumerate(sorted(players))}


def build_total_rapm_matrix(stints: pd.DataFrame, player_index: dict[int, int] | None = None) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, dict[int, int]]:
    stints = _valid_lineup_rows(stints, "home_players", "away_players")
    if player_index is None:
        player_index = player_index_from_stints(stints)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    y: list[float] = []
    weights: list[float] = []

    for _, row in stints.iterrows():
        poss = (float(row.get("home_possessions", 0) or 0) + float(row.get("away_possessions", 0) or 0)) / 2.0
        if poss <= 0:
            continue
        for player_id in _iter_player_ids(row.get("home_players")):
            col = player_index.get(int(player_id))
            if col is not None:
                rows.append(len(y))
                cols.append(col)
                data.append(1.0)
        for player_id in _iter_player_ids(row.get("away_players")):
            col = player_index.get(int(player_id))
            if col is not None:
                rows.append(len(y))
                cols.append(col)
                data.append(-1.0)
        y.append((float(row.get("points_home", 0)) - float(row.get("points_away", 0))) * 100.0 / poss)
        weights.append(poss)

    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(y), len(player_index)), dtype=float)
    return matrix, np.asarray(y, dtype=float), np.asarray(weights, dtype=float), player_index


def build_offdef_possession_matrix(possessions: pd.DataFrame, player_index: dict[int, int] | None = None) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, dict[int, int]]:
    possessions = _valid_lineup_rows(possessions, "offense_players", "defense_players")
    if player_index is None:
        players = _players_from_rows(possessions.get("offense_players", [])) | _players_from_rows(possessions.get("defense_players", []))
        player_index = {player_id: idx for idx, player_id in enumerate(sorted(players))}

    n_players = len(player_index)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    y: list[float] = []
    weights: list[float] = []
    baseline_pp100 = float(possessions["points_scored"].mean() * 100.0) if not possessions.empty and "points_scored" in possessions else 0.0
    for _, row in possessions.iterrows():
        row_pos = len(y)
        for player_id in _iter_player_ids(row.get("offense_players")):
            col = player_index.get(int(player_id))
            if col is not None:
                rows.append(row_pos)
                cols.append(col)
                data.append(1.0)
        for player_id in _iter_player_ids(row.get("defense_players")):
            col = player_index.get(int(player_id))
            if col is not None:
                rows.append(row_pos)
                cols.append(n_players + col)
                data.append(-1.0)
        expected_pp100 = row.get("expected_points_per_100")
        if expected_pp100 is None or pd.isna(expected_pp100):
            expected_points = row.get("expected_points_scored")
            expected_pp100 = baseline_pp100 if expected_points is None or pd.isna(expected_points) else float(expected_points) * 100.0
        y.append(float(row.get("points_scored", 0)) * 100.0 - float(expected_pp100))
        weights.append(1.0)

    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(y), n_players * 2), dtype=float)
    return matrix, np.asarray(y, dtype=float), np.asarray(weights, dtype=float), player_index
