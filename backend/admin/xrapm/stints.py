from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .lineups import elapsed_seconds, sort_events
from .canonical import align_scoreboard

SCORING_VERSION = "2"


def build_game_stints(lineups: pd.DataFrame, possessions: pd.DataFrame, events: pd.DataFrame, box_team_game: pd.DataFrame | None = None) -> pd.DataFrame:
    columns = [
        "game_id",
        "stint_id",
        "season",
        "period",
        "start_elapsed",
        "start_event_order",
        "end_event_order",
        "end_elapsed",
        "home_team_id",
        "away_team_id",
        "home_players",
        "away_players",
        "home_possessions",
        "away_possessions",
        "points_home",
        "points_away",
        "duration_seconds",
        "garbage_time_flag",
        "valid_lineup",
    ]
    if lineups.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for _, seg in lineups.iterrows():
        start = float(seg["start_elapsed"])
        end = float(seg["end_elapsed"])
        if "lineup_segment_id" in possessions:
            poss = possessions[possessions["lineup_segment_id"].eq(int(seg["segment_id"]))].copy()
        else:
            poss = possessions[(possessions["start_elapsed"] >= start) & (possessions["start_elapsed"] < end)].copy()
        home_team_id = int(seg["home_team_id"])
        away_team_id = int(seg["away_team_id"])
        home_poss = poss[poss["offense_team_id"].astype(int).eq(home_team_id)]
        away_poss = poss[poss["offense_team_id"].astype(int).eq(away_team_id)]
        rows.append(
            {
                "game_id": seg["game_id"],
                "stint_id": int(seg["segment_id"]),
                "season": seg["season"],
                "period": seg.get("period"),
                "start_elapsed": start,
                "start_event_order": seg.get("start_event_order"),
                "end_event_order": seg.get("end_event_order"),
                "end_elapsed": end,
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "home_players": list(seg["home_players"]),
                "away_players": list(seg["away_players"]),
                "home_possessions": int(len(home_poss)),
                "away_possessions": int(len(away_poss)),
                "points_home": 0,
                "points_away": 0,
                "duration_seconds": max(0.0, end - start),
                "garbage_time_flag": bool(poss["garbage_time_flag"].any()) if not poss.empty else False,
                "valid_lineup": bool(seg.get("valid_lineup")),
            }
        )
    stints = pd.DataFrame(rows, columns=columns)
    return score_game_stints(stints, events, box_team_game)


def score_game_stints(stints: pd.DataFrame, events: pd.DataFrame,
                      box_team_game: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score every segment, including invalid lineups, independently of possessions.

    Use event ordinals when available, otherwise the score strictly before the
    boundary time. The last segment includes the final buzzer.
    """
    out = stints.copy()
    if out.empty:
        return out
    if out.game_id.nunique() != 1 or events.empty:
        raise ValueError("Stint scoring requires events for exactly one game")
    game_id = str(out.game_id.iloc[0])
    ev = sort_events(events[events.game_id.astype(str).eq(game_id)]).copy()
    if ev.empty:
        raise ValueError(f"Missing scoring events for {game_id}")
    ev, swapped = align_scoreboard(ev, int(out.home_team_id.iloc[0]), int(out.away_team_id.iloc[0]))
    out["scoreboard_swapped"] = swapped
    times = np.array([elapsed_seconds(p, c) for p, c in zip(ev.period, ev.clock)])
    scores = ev[["score_home", "score_away"]].apply(pd.to_numeric, errors="coerce").ffill().fillna(0).cummax().to_numpy()
    def before(boundaries):
        indices = np.searchsorted(times, boundaries, side="left")
        return np.vstack([np.zeros((1, 2)), scores])[indices]
    if {"start_event_order", "end_event_order"} <= set(out) and out[["start_event_order", "end_event_order"]].notna().all().all():
        # New lineups preserve chronological event ordinals, resolving same-clock
        # substitutions. Old cached lineups use strict time boundaries instead.
        padded = np.vstack([np.zeros((1, 2)), scores])
        start_order = out.start_event_order.astype(int).to_numpy().copy()
        # -1 denotes the beginning of this period, not the beginning of the game.
        for i in np.flatnonzero(start_order < 0):
            if "period" not in out or pd.isna(out.period.iloc[i]):
                raise ValueError("Period is required for a period-start event sentinel")
            positions = np.flatnonzero(ev.period.to_numpy() == int(out.period.iloc[i]))
            if not len(positions):
                raise ValueError("Missing events for stint period")
            start_order[i] = positions[0]
        starts = padded[start_order.clip(0, len(scores))]
        ends = padded[out.end_event_order.astype(int).to_numpy().clip(0, len(scores))]
    else:
        starts = before(out.start_elapsed.to_numpy())
        ends = before(out.end_elapsed.to_numpy())
    last = np.lexsort((out.start_elapsed.to_numpy(), out.end_elapsed.to_numpy()))[-1]
    ends[last] = scores[-1]
    out[["points_home", "points_away"]] = (ends - starts).astype(int)
    if (out[["points_home", "points_away"]] < 0).any().any():
        raise ValueError(f"Negative scoreboard delta for {game_id}")
    # Scale counts using actual advanced-box possessions, preserving the parsed
    # distribution; use duration only when a side has no parsed possessions.
    if box_team_game is not None and not box_team_game.empty:
        box = box_team_game[box_team_game.game_id.astype(str).eq(game_id)].set_index("team_id")
        for side in ("home", "away"):
            team = int(out[f"{side}_team_id"].iloc[0])
            if team not in box.index:
                raise ValueError(f"Missing official box for {game_id}, team {team}")
            official = float(box.loc[team, "possessions"])
            col = f"{side}_possessions"
            total = out[col].sum()
            if np.isfinite(official) and official > 0:
                if total > 0:
                    out[col] = out[col].astype(float) * official / total
                else:
                    duration = out.duration_seconds.sum()
                    if duration <= 0:
                        raise ValueError(f"No duration for {game_id}")
                    out[col] = out.duration_seconds * official / duration
    out["scoring_version"] = SCORING_VERSION
    return out



def scoring_quality(stints: pd.DataFrame, games: pd.DataFrame, possessions: pd.DataFrame) -> dict[str, Any]:
    """Compare both training targets with independent official team-game scores."""
    totals = stints.groupby('game_id')[['points_home', 'points_away']].sum()
    official = games.set_index('game_id')[['official_points_home', 'official_points_away']]
    checked = official.join(totals)
    matches = checked.points_home.eq(checked.official_points_home) & checked.points_away.eq(checked.official_points_away)
    parsed = possessions.groupby(['game_id', 'offense_team_id']).points_scored.sum() if not possessions.empty else pd.Series(dtype=float)
    possession_matches = {}
    for _, game in games.iterrows():
        possession_matches[game.game_id] = all(
            parsed.get((game.game_id, int(game[f'{side}_team_id'])), 0) == game[f'official_points_{side}']
            for side in ('home', 'away'))
    stints['scoring_valid'] = stints.game_id.map(matches).fillna(False)
    possessions['scoring_valid'] = possessions.get('game_id', pd.Series(index=possessions.index, dtype=str)).map(possession_matches).fillna(False)
    margin = checked.points_home - checked.points_away
    official_margin = checked.official_points_home - checked.official_points_away
    corr = margin.corr(official_margin) if len(checked) > 1 and margin.std() > 0 and official_margin.std() > 0 else None
    return dict(game_count=len(checked), exact_match_share=float(matches.mean()) if len(matches) else 0.,
                margin_correlation=float(corr) if corr is not None and np.isfinite(corr) else None,
                mismatched_game_ids=matches[~matches].index.tolist(),
                possession_mismatched_game_ids=[g for g, ok in possession_matches.items() if not ok])
