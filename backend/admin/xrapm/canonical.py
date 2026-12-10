from __future__ import annotations

from typing import Any

from .lineups import sort_events

import numpy as np
import pandas as pd

from admin.pbp_game_states import _normalize_game_id, _safe_str  # type: ignore


def _to_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _date_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return parsed.dt.strftime("%Y-%m-%d").fillna(series.map(_safe_str))


def _col(df: pd.DataFrame, name: str, default: Any = "") -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def build_games(team_logs: pd.DataFrame, *, season: str, phase: str = "regular") -> pd.DataFrame:
    if team_logs.empty:
        return pd.DataFrame(
            columns=[
                "game_id",
                "season",
                "game_date",
                "home_team_id",
                "away_team_id",
                "home_team",
                "away_team",
                "is_playoffs",
                "neutral_site_flag",
                "game_type",
            ]
        )

    d = team_logs.copy()
    d["game_id"] = d["game_id"].map(_normalize_game_id)
    d["game_type_norm"] = d.get("game_type", "").map(lambda v: _safe_str(v).strip().lower())
    if phase == "regular":
        d = d[~d["game_type_norm"].isin(["playoffs", "playoff", "play_in", "playin", "all_star"])].copy()
    elif phase == "playoffs":
        d = d[d["game_type_norm"].isin(["playoffs", "playoff", "play_in", "playin"])].copy()

    out = pd.DataFrame(
        {
            "game_id": d["game_id"],
            "season": season,
            "game_date": _date_series(d["game_date"]),
            "home_team_id": _to_numeric(d["team_id_home"]).astype(int),
            "away_team_id": _to_numeric(d["team_id_road"]).astype(int),
            "home_team": d["team_abbreviation_home"].map(_safe_str),
            "away_team": d["team_abbreviation_road"].map(_safe_str),
            "is_playoffs": d["game_type_norm"].isin(["playoffs", "playoff"]),
            "neutral_site_flag": d.get("neutral_site", False).fillna(False).astype(bool),
            "game_type": d.get("game_type", "").map(_safe_str),
            "official_points_home": pd.to_numeric(_col(d, "pts_home", np.nan), errors="coerce"),
            "official_points_away": pd.to_numeric(_col(d, "pts_road", np.nan), errors="coerce"),
        }
    )
    return out.drop_duplicates("game_id").sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def build_players(player_bios: pd.DataFrame) -> pd.DataFrame:
    if player_bios.empty:
        return pd.DataFrame(columns=["player_id", "player_name", "birthdate", "height_inches", "weight_lbs"])

    d = player_bios.copy()
    id_col = "person_id" if "person_id" in d.columns else "player_id"
    name_col = "display_first_last" if "display_first_last" in d.columns else "player_name"
    out = pd.DataFrame(
        {
            "player_id": _to_numeric(d[id_col]).astype(int),
            "player_name": _col(d, name_col).map(_safe_str),
            "birthdate": _col(d, "birthdate").map(_safe_str),
            "height_inches": _to_numeric(_col(d, "height_inches", 0)),
            "weight_lbs": _to_numeric(_col(d, "weight_lbs", 0)),
        }
    )
    out = out[out["player_id"] > 0].copy()
    return out.drop_duplicates("player_id", keep="last").sort_values("player_id").reset_index(drop=True)


def align_scoreboard(events: pd.DataFrame, home_team_id: int, away_team_id: int) -> tuple[pd.DataFrame, bool]:
    """Resolve source home/away labels from the teams that actually scored.

    Neutral-site and rescheduled games can have source sides reversed relative
    to team logs. Require overwhelming event-level evidence before swapping;
    never infer sides solely from the final score or winning team.
    """
    ev = sort_events(events).copy()
    if ev.empty or not {"event_type", "team_id"} <= set(ev):
        return ev, False
    scores = ev[["score_home", "score_away"]].apply(pd.to_numeric, errors="coerce").ffill().fillna(0).cummax()
    delta = scores.diff().fillna(scores)
    scoring = ev.event_type.isin(["2pt", "3pt", "made shot", "freethrow", "free throw"])
    home_score = delta.score_home.gt(0) & delta.score_away.eq(0) & scoring
    away_score = delta.score_away.gt(0) & delta.score_home.eq(0) & scoring
    correct = ((home_score & ev.team_id.eq(home_team_id)) | (away_score & ev.team_id.eq(away_team_id))).sum()
    reversed_count = ((home_score & ev.team_id.eq(away_team_id)) | (away_score & ev.team_id.eq(home_team_id))).sum()
    swapped = bool(reversed_count >= 10 and reversed_count / max(1, correct + reversed_count) >= .9)
    if swapped:
        ev[["score_home", "score_away"]] = ev[["score_away", "score_home"]].to_numpy()
    return ev, swapped


def build_pbp_events(pbp: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game_id",
        "event_number",
        "period",
        "clock",
        "event_type",
        "team_id",
        "player_id",
        "player2_id",
        "player3_id",
        "points_scored",
        "score_home",
        "score_away",
        "description",
    ]
    if pbp.empty:
        return pd.DataFrame(columns=columns)

    d = pbp.copy()
    d["game_id"] = d.get("game_id", d.get("gameId", "")).map(_normalize_game_id)
    allowed_games = set(games["game_id"].map(_normalize_game_id)) if not games.empty else None
    if allowed_games is not None:
        d = d[d["game_id"].isin(allowed_games)].copy()

    action_number = _to_numeric(d.get("actionNumber", pd.Series(index=d.index))).astype(int)
    d = d.assign(_action_number=action_number)
    d = sort_events(d).copy()
    action_number = d["_action_number"].astype(int)
    raw_score_home = _to_numeric(d.get("scoreHome", pd.Series(index=d.index)), default=0)
    raw_score_away = _to_numeric(d.get("scoreAway", pd.Series(index=d.index)), default=0)
    # Some corrected actions are appended with stale score snapshots. Order by
    # game clock before taking the monotone scoreboard, then derive deltas.
    score_home = raw_score_home.groupby(d["game_id"]).cummax().astype(int)
    score_away = raw_score_away.groupby(d["game_id"]).cummax().astype(int)
    score_total = score_home + score_away
    previous_score_total = score_total.groupby(d["game_id"]).shift(1).fillna(0)
    score_delta = (score_total - previous_score_total).clip(lower=0)
    event_type = d.get("actionType", "").map(lambda v: _safe_str(v).strip().lower())
    shot_value = _to_numeric(d.get("shotValue", pd.Series(index=d.index)), default=0)
    is_field_goal = event_type.isin(["2pt", "3pt", "made shot"])
    is_free_throw = event_type.isin(["freethrow", "free throw"])
    expected_points = pd.Series(0, index=d.index, dtype=float)
    is_three = (event_type.eq("3pt") | shot_value.eq(3) | score_delta.eq(3)
                | _col(d, "description").str.contains(r"3PT|3-pt|three.point", case=False, regex=True, na=False))
    expected_points = expected_points.mask(is_field_goal, np.where(is_three, 3, 2))
    expected_points = expected_points.mask(is_free_throw, 1)
    points_scored = score_delta.where(expected_points.gt(0), 0).clip(lower=0)
    points_scored = np.minimum(points_scored, expected_points).astype(int)

    out = pd.DataFrame(
        {
            "game_id": d["game_id"],
            "event_number": action_number,
            "period": _to_numeric(d.get("period", pd.Series(index=d.index))).astype(int),
            "clock": d.get("clock", "").map(_safe_str),
            "event_type": d.get("actionType", "").map(lambda v: _safe_str(v).strip().lower()),
            "team_id": _to_numeric(d.get("teamId", pd.Series(index=d.index))).astype(int),
            "player_id": _to_numeric(d.get("personId", pd.Series(index=d.index))).astype(int),
            "player2_id": 0,
            "player3_id": 0,
            "points_scored": points_scored,
            "score_home": score_home,
            "score_away": score_away,
            "description": d.get("description", "").map(_safe_str),
        }
    )
    if {"home_team_id", "away_team_id"} <= set(games):
        sides = games.set_index("game_id")
        frames = []
        for gid, frame in out.groupby("game_id", sort=False):
            game = sides.loc[gid]
            aligned, _ = align_scoreboard(frame, int(game.home_team_id), int(game.away_team_id))
            frames.append(aligned)
        out = pd.concat(frames, ignore_index=True) if frames else out
    return out.sort_values(["game_id", "period", "event_number"], kind="stable").reset_index(drop=True)


def _minutes_to_float(value: Any) -> float:
    text = _safe_str(value)
    if not text:
        return 0.0
    if ":" in text:
        parts = text.split(":")
        try:
            return float(parts[0]) + (float(parts[1]) / 60.0)
        except Exception:
            return 0.0
    try:
        return float(text)
    except Exception:
        return 0.0


def build_box_player_game(players: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game_id",
        "player_id",
        "player_name",
        "team_id",
        "team",
        "starter_flag",
        "minutes",
        "points",
        "fgm",
        "fga",
        "fg3m",
        "fg3a",
        "ftm",
        "fta",
        "orb",
        "drb",
        "trb",
        "ast",
        "stl",
        "blk",
        "tov",
        "pf",
        "plus_minus",
        "game_date",
        "season",
    ]
    if players.empty:
        return pd.DataFrame(columns=columns)

    d = players.copy()
    out = pd.DataFrame(
        {
            "game_id": d["game_id"].map(_normalize_game_id),
            "player_id": _to_numeric(d["person_id"]).astype(int),
            "player_name": (_col(d, "first_name").map(_safe_str) + " " + _col(d, "family_name").map(_safe_str)).str.strip(),
            "team_id": _to_numeric(d["team_id"]).astype(int),
            "team": _col(d, "team_tricode").map(_safe_str),
            "starter_flag": _col(d, "position").map(lambda v: bool(_safe_str(v).strip())),
            "minutes": d.get("minutes", "").map(_minutes_to_float),
            "points": _to_numeric(d.get("points", pd.Series(index=d.index))).astype(int),
            "fgm": _to_numeric(d.get("field_goals_made", pd.Series(index=d.index))).astype(int),
            "fga": _to_numeric(d.get("field_goals_attempted", pd.Series(index=d.index))).astype(int),
            "fg3m": _to_numeric(d.get("three_pointers_made", pd.Series(index=d.index))).astype(int),
            "fg3a": _to_numeric(d.get("three_pointers_attempted", pd.Series(index=d.index))).astype(int),
            "ftm": _to_numeric(d.get("free_throws_made", pd.Series(index=d.index))).astype(int),
            "fta": _to_numeric(d.get("free_throws_attempted", pd.Series(index=d.index))).astype(int),
            "orb": _to_numeric(d.get("rebounds_offensive", pd.Series(index=d.index))).astype(int),
            "drb": _to_numeric(d.get("rebounds_defensive", pd.Series(index=d.index))).astype(int),
            "trb": _to_numeric(d.get("rebounds_total", pd.Series(index=d.index))).astype(int),
            "ast": _to_numeric(d.get("assists", pd.Series(index=d.index))).astype(int),
            "stl": _to_numeric(d.get("steals", pd.Series(index=d.index))).astype(int),
            "blk": _to_numeric(d.get("blocks", pd.Series(index=d.index))).astype(int),
            "tov": _to_numeric(d.get("turnovers", pd.Series(index=d.index))).astype(int),
            "pf": _to_numeric(d.get("fouls_personal", pd.Series(index=d.index))).astype(int),
            "plus_minus": _to_numeric(d.get("plus_minus_points", pd.Series(index=d.index))).astype(int),
            "game_date": _date_series(_col(d, "game_date")),
            "season": _col(d, "season").map(_safe_str),
        }
    )
    out = out[(out["game_id"] != "") & (out["player_id"] > 0)].copy()
    return out[columns].sort_values(["game_date", "game_id", "team_id", "minutes"], ascending=[True, True, True, False], kind="stable").reset_index(drop=True)


def build_box_team_game(teams: pd.DataFrame, advanced: pd.DataFrame) -> pd.DataFrame:
    if teams.empty:
        return pd.DataFrame()
    d = teams.copy()
    d["game_id"] = d["game_id"].map(_normalize_game_id)
    adv = advanced.copy() if advanced is not None else pd.DataFrame()
    if not adv.empty:
        adv["game_id"] = adv["game_id"].map(_normalize_game_id)
        poss_rows = []
        for side in ("home", "road"):
            poss_rows.append(
                pd.DataFrame(
                    {
                        "game_id": adv["game_id"],
                        "team_id": _to_numeric(adv[f"team_id_{side}"]).astype(int),
                        "possessions": _to_numeric(adv[f"possessions_{side}"]),
                    }
                )
            )
        poss = pd.concat(poss_rows, ignore_index=True)
        d = d.merge(poss, on=["game_id", "team_id"], how="left")
    else:
        d["possessions"] = pd.NA

    out = pd.DataFrame(
        {
            "game_id": d["game_id"],
            "team_id": _to_numeric(d["team_id"]).astype(int),
            "team": _col(d, "team_tricode").map(_safe_str),
            "possessions": _to_numeric(d.get("possessions", pd.Series(index=d.index)), default=0),
            "points": _to_numeric(d.get("points", pd.Series(index=d.index))).astype(int),
            "fga": _to_numeric(d.get("field_goals_attempted", pd.Series(index=d.index))).astype(int),
            "fta": _to_numeric(d.get("free_throws_attempted", pd.Series(index=d.index))).astype(int),
            "orb": _to_numeric(d.get("rebounds_offensive", pd.Series(index=d.index))).astype(int),
            "drb": _to_numeric(d.get("rebounds_defensive", pd.Series(index=d.index))).astype(int),
            "tov": _to_numeric(d.get("turnovers", pd.Series(index=d.index))).astype(int),
            "fg3a": _to_numeric(d.get("three_pointers_attempted", pd.Series(index=d.index))).astype(int),
            "fg3m": _to_numeric(d.get("three_pointers_made", pd.Series(index=d.index))).astype(int),
            "game_date": _date_series(_col(d, "game_date")),
            "season": _col(d, "season").map(_safe_str),
        }
    )
    return out.sort_values(["game_date", "game_id", "team_id"], kind="stable").reset_index(drop=True)
