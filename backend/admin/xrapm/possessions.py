from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from admin.pbp_game_states import _normalize_game_id, _safe_str  # type: ignore
from .lineups import _on_court_actor, elapsed_seconds, sort_events


def _as_int(value: Any) -> int:
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return 0
    return int(num)


def _event_type(row: pd.Series) -> str:
    return _safe_str(row.get("event_type") or row.get("actionType")).strip().lower()


def _description(row: pd.Series) -> str:
    return _safe_str(row.get("description")).lower()


def _is_free_throw(row: pd.Series) -> bool:
    return _event_type(row) in {"freethrow", "free throw"} or "free throw" in _description(row)


def _is_field_goal(row: pd.Series) -> bool:
    event_type = _event_type(row)
    return event_type in {"2pt", "3pt", "made shot", "missed shot"} or _as_int(row.get("isFieldGoal")) == 1


def _is_made(row: pd.Series) -> bool:
    desc = _description(row)
    result = _safe_str(row.get("shotResult")).lower()
    return result == "made" or ("miss" not in desc and bool(row.get("points_scored", 0)))


def _is_rebound(row: pd.Series) -> bool:
    event_type = _event_type(row)
    return event_type == "rebound" or "rebound" in _description(row)


def _is_turnover(row: pd.Series) -> bool:
    return _event_type(row) == "turnover"


def _team_id(row: pd.Series) -> int:
    return _as_int(row.get("team_id", row.get("teamId")))


def _points(row: pd.Series) -> int:
    if "points_scored" in row:
        return max(0, _as_int(row.get("points_scored")))
    return max(0, _as_int(row.get("shotValue")) if _is_made(row) else 0)


def _next_non_admin(events: pd.DataFrame, idx: int) -> Optional[pd.Series]:
    for next_idx in range(idx + 1, len(events)):
        row = events.iloc[next_idx]
        if _event_type(row) not in {"substitution", "timeout", "period", "game"}:
            return row
    return None


def _lineup_row(lineups: pd.DataFrame, at_elapsed: float, *,
                event_order: Optional[int] = None, period: Optional[int] = None,
                actor: int = 0, team_id: int = 0) -> Optional[pd.Series]:
    candidates = lineups
    if period is not None and "period" in candidates:
        candidates = candidates[candidates["period"].eq(period)]
    if event_order is not None and {"start_event_order", "end_event_order"} <= set(candidates.columns):
        matches = candidates[(candidates["start_event_order"] <= event_order) &
                             (candidates["end_event_order"] > event_order)]
    else:
        matches = candidates[(candidates["start_elapsed"] <= at_elapsed) &
                             (candidates["end_elapsed"] > at_elapsed)]
        if matches.empty and not candidates.empty and at_elapsed == candidates["end_elapsed"].max():
            matches = candidates[candidates["end_elapsed"].eq(at_elapsed)].tail(1)
    if matches.empty:
        return None
    row = matches.iloc[0]
    side = "home_players" if team_id == int(row["home_team_id"]) else "away_players"
    if actor and actor != team_id and actor not in _players(row.get(side)) and event_order is not None:
        # Corrected actions can arrive after the player's same-clock sub-out.
        prior = candidates[candidates["end_elapsed"].eq(at_elapsed)]
        if "end_event_order" in prior:
            prior = prior[prior["end_event_order"].le(event_order)]
        prior = prior[prior[side].map(lambda ids: actor in ids)]
        identities = {(tuple(r["home_players"]), tuple(r["away_players"])) for _, r in prior.iterrows()}
        if len(identities) == 1:
            row = prior.iloc[-1]
    return row


def _players(value: Any) -> list[int]:
    return [] if value is None else [int(v) for v in value]


def _lineup_for_elapsed(lineups: pd.DataFrame, at_elapsed: float, home_team_id: int) -> tuple[list[int], list[int]]:
    row = _lineup_row(lineups, at_elapsed)
    if row is None:
        return [], []
    return _players(row.get("home_players")), _players(row.get("away_players"))


def parse_game_possessions(
    events: pd.DataFrame,
    lineups: pd.DataFrame,
    *,
    game_id: str,
    season: str,
    home_team_id: int,
    away_team_id: int,
) -> pd.DataFrame:
    columns = [
        "game_id",
        "possession_id",
        "season",
        "period",
        "start_elapsed",
        "end_elapsed",
        "offense_team_id",
        "defense_team_id",
        "offense_players",
        "defense_players",
        "valid_lineup",
        "lineup_segment_id",
        "points_scored",
        "turnover_flag",
        "shooting_foul_flag",
        "non_shooting_foul_flag",
        "offensive_rebound_flag",
        "defensive_rebound_flag",
        "fta",
        "fga2",
        "fga3",
        "fgm2",
        "fgm3",
        "orb",
        "tov",
        "home_flag",
        "score_margin_start_from_offense_pov",
        "garbage_time_flag",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)

    game_id_norm = _normalize_game_id(game_id)
    game_events = sort_events(events[events["game_id"].map(_normalize_game_id).eq(game_id_norm)].copy()).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    current: Optional[dict[str, Any]] = None
    pending_foul: Optional[pd.Series] = None
    possession_id = 0
    last_shot_team: Optional[int] = None
    last_score_home = 0
    last_score_away = 0

    def start_possession(row: pd.Series) -> None:
        nonlocal current, pending_foul
        offense = _team_id(row)
        if offense not in {int(home_team_id), int(away_team_id)}:
            return
        at_elapsed = elapsed_seconds(_as_int(row.get("period")), row.get("clock"))
        lineup_row = _lineup_row(lineups, at_elapsed, event_order=_as_int(row.get("event_order")),
                                 period=_as_int(row.get("period")), actor=_on_court_actor(row.to_dict()),
                                 team_id=offense)
        home_players = _players(lineup_row.get("home_players")) if lineup_row is not None else []
        away_players = _players(lineup_row.get("away_players")) if lineup_row is not None else []
        valid = (lineup_row is not None and bool(lineup_row.get("valid_lineup", False))
                 and len(set(home_players)) == len(home_players) == 5
                 and len(set(away_players)) == len(away_players) == 5
                 and not set(home_players) & set(away_players))
        actor = _on_court_actor(row.to_dict())
        if actor and actor != offense:
            side_players = home_players if offense == int(home_team_id) else away_players
            valid = valid and actor in side_players
        offense_players = home_players if offense == int(home_team_id) else away_players
        defense_players = away_players if offense == int(home_team_id) else home_players
        defense = int(away_team_id) if offense == int(home_team_id) else int(home_team_id)
        margin = (last_score_home - last_score_away) if offense == int(home_team_id) else (last_score_away - last_score_home)
        current = {
            "game_id": game_id_norm,
            "possession_id": possession_id,
            "season": season,
            "period": _as_int(row.get("period")),
            "start_elapsed": at_elapsed,
            "end_elapsed": at_elapsed,
            "offense_team_id": offense,
            "defense_team_id": defense,
            "offense_players": offense_players,
            "defense_players": defense_players,
            "valid_lineup": bool(valid),
            "lineup_segment_id": int(lineup_row["segment_id"]) if lineup_row is not None and "segment_id" in lineup_row else -1,
            "points_scored": 0,
            "turnover_flag": False,
            "shooting_foul_flag": False,
            "non_shooting_foul_flag": False,
            "offensive_rebound_flag": False,
            "defensive_rebound_flag": False,
            "fta": 0,
            "fga2": 0,
            "fga3": 0,
            "fgm2": 0,
            "fgm3": 0,
            "orb": 0,
            "tov": 0,
            "home_flag": offense == int(home_team_id),
            "score_margin_start_from_offense_pov": int(margin),
            "garbage_time_flag": abs(int(margin)) >= 25 and at_elapsed >= 2160,
        }

        if pending_foul is not None:
            if (_as_int(pending_foul.get("period")) == current["period"]
                    and _team_id(pending_foul) != offense):
                shooting = "shooting" in _description(pending_foul)
                current["shooting_foul_flag"] = shooting
                current["non_shooting_foul_flag"] = not shooting
            pending_foul = None

    def close_possession(row: pd.Series) -> None:
        nonlocal current, possession_id
        if current is None:
            return
        current["end_elapsed"] = elapsed_seconds(_as_int(row.get("period")), row.get("clock"))
        rows.append(current)
        possession_id += 1
        current = None

    for idx, row in game_events.iterrows():
        event_type = _event_type(row)
        team = _team_id(row)
        if event_type in {"substitution", "timeout", "period", "game"}:
            continue

        # A period boundary or a new attacking team ends a lingering possession.
        # Fouls identify the committing team and cannot establish ball ownership.
        if current is not None and (
            _as_int(row.get("period")) != current["period"]
            or ((_is_field_goal(row) or _is_free_throw(row) or _is_turnover(row))
                and team in {int(home_team_id), int(away_team_id)}
                and team != current["offense_team_id"])
        ):
            close_possession(row)
        if current is None and team in {int(home_team_id), int(away_team_id)} and (
            _is_field_goal(row) or _is_free_throw(row) or _is_turnover(row)
        ):
            start_possession(row)
        if current is None:
            if "foul" in event_type:
                pending_foul = row
            continue

        current["end_elapsed"] = elapsed_seconds(_as_int(row.get("period")), row.get("clock"))
        if _is_field_goal(row):
            shot_value = 3 if (_as_int(row.get("shotValue")) == 3 or event_type == "3pt" or _points(row) == 3 or "3pt" in _description(row) or "3-pt" in _description(row)) else 2
            if shot_value == 3:
                current["fga3"] += 1
            else:
                current["fga2"] += 1
            if _is_made(row):
                if shot_value == 3:
                    current["fgm3"] += 1
                else:
                    current["fgm2"] += 1
                current["points_scored"] += _points(row) or shot_value
                next_row = _next_non_admin(game_events, idx)
                if next_row is None or not (_is_free_throw(next_row) and _team_id(next_row) == current["offense_team_id"]):
                    close_possession(row)
            last_shot_team = team
        elif _is_free_throw(row):
            current["fta"] += 1
            current["points_scored"] += _points(row)
            desc = _description(row)
            if "technical" not in desc and (" of 1" in desc or " of 2" in desc or " of 3" in desc):
                if "1 of 1" in desc or "2 of 2" in desc or "3 of 3" in desc:
                    next_row = _next_non_admin(game_events, idx)
                    if next_row is None or not _is_rebound(next_row):
                        close_possession(row)
            last_shot_team = team
        elif _is_turnover(row):
            current["turnover_flag"] = True
            current["tov"] += 1
            close_possession(row)
            last_shot_team = None
        elif _is_rebound(row):
            if last_shot_team and team == last_shot_team:
                current["offensive_rebound_flag"] = True
                current["orb"] += 1
            elif last_shot_team:
                current["defensive_rebound_flag"] = True
                close_possession(row)
            last_shot_team = None
        elif "foul" in event_type:
            desc = _description(row)
            if "shooting" in desc:
                current["shooting_foul_flag"] = True
            else:
                current["non_shooting_foul_flag"] = True

        score_home = _as_int(row.get("score_home", row.get("scoreHome")))
        score_away = _as_int(row.get("score_away", row.get("scoreAway")))
        if score_home or score_away:
            last_score_home = score_home
            last_score_away = score_away

    if current is not None:
        rows.append(current)

    return pd.DataFrame(rows, columns=columns)
