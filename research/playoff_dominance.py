#!/usr/bin/env python3
"""
Research whether regular-season dominance windows predict playoff success.

Dominance definition:
  - regular season only, plus NBA Cup semifinals
  - trailing 20-game adjusted net rating for each team
  - number one in the league on any regular-season game date

Outputs are written to research/outputs/playoff_dominance/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from config import (  # type: ignore  # noqa: E402
    DEFAULT_NBA_DATA_REPO_DIR,
    build_data_filename,
    get_available_seasons,
    resolve_data_file_path,
)


DEFAULT_OUTPUT_DIR = ROOT_DIR / "research" / "outputs" / "playoff_dominance"
REGULAR_EXCLUDED_GAME_TYPES = {"playoffs", "play_in", "nba_cup_final"}
PLAYOFF_GAME_TYPES = {"playoffs"}
WINDOW_GAMES = 20
RANK_CUTOFF = 1
MATCH_WIN_PCT_CALIPER = 0.025
WIN_PCT_BINS = [-math.inf, 0.550, 0.600, 0.650, math.inf]
WIN_PCT_LABELS = ["<.550", ".550-.599", ".600-.649", ".650+"]


@dataclass(frozen=True)
class AnalysisConfig:
    repo_dir: Path
    output_dir: Path
    seasons: list[str]
    window_games: int
    rank_cutoff: int


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(description="Analyze playoff teams with rank-1 trailing-window dominance")
    parser.add_argument(
        "--repo-dir",
        default=str(DEFAULT_NBA_DATA_REPO_DIR),
        help="Path to the NBA_Data repository",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for generated research outputs",
    )
    parser.add_argument(
        "--start-season",
        default="2000-01",
        help="First season to include, in YYYY-YY format",
    )
    parser.add_argument(
        "--end-season",
        default=None,
        help="Last season to include, in YYYY-YY format; defaults to the current available season",
    )
    parser.add_argument(
        "--window-games",
        type=int,
        default=WINDOW_GAMES,
        help="Trailing game window length for dominance detection",
    )
    parser.add_argument(
        "--rank-cutoff",
        type=int,
        default=RANK_CUTOFF,
        help="Rank cutoff for dominance detection; 1 means number one in the league",
    )
    args = parser.parse_args()

    all_seasons = list(get_available_seasons())
    if args.start_season not in all_seasons:
        raise ValueError(f"Unknown start season: {args.start_season}")
    end_season = args.end_season or all_seasons[-1]
    if end_season not in all_seasons:
        raise ValueError(f"Unknown end season: {end_season}")

    start_idx = all_seasons.index(args.start_season)
    end_idx = all_seasons.index(end_season)
    if start_idx > end_idx:
        raise ValueError("--start-season must be before --end-season")

    return AnalysisConfig(
        repo_dir=Path(args.repo_dir).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        seasons=all_seasons[start_idx : end_idx + 1],
        window_games=max(1, int(args.window_games)),
        rank_cutoff=max(1, int(args.rank_cutoff)),
    )


def normalize_game_type(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    if text == "playoff":
        return "playoffs"
    if text == "playin":
        return "play_in"
    if not text:
        return "regular_season"
    return text


def normalize_game_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits or text


def parse_game_dates(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    missing = parsed.isna() & text.ne("") & text.ne("nan")
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text.loc[missing], format="%m/%d/%y", errors="coerce")
    missing = parsed.isna() & text.ne("") & text.ne("nan")
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text.loc[missing], errors="coerce")
    return parsed


def playoff_id_round(value: Any) -> int | None:
    digits = normalize_game_id(value)
    if len(digits) < 3:
        return None
    try:
        round_num = int(digits[-3])
    except ValueError:
        return None
    return round_num if 1 <= round_num <= 4 else None


def team_pair(team_a: str, team_b: str) -> tuple[str, str]:
    return tuple(sorted((str(team_a).upper(), str(team_b).upper())))


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator is None or pd.isna(denominator) or float(denominator) == 0:
        return float("nan")
    return float(numerator) / float(denominator)


def rating(points: float, possessions: float) -> float:
    return safe_divide(points, possessions) * 100.0


def net_rating(points_for: float, off_poss: float, points_against: float, def_poss: float) -> float:
    return rating(points_for, off_poss) - rating(points_against, def_poss)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def read_season_frames(season: str, repo_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    logs_path = resolve_data_file_path(build_data_filename("team_game_logs", season), repo_dir=repo_dir)
    adv_path = resolve_data_file_path(build_data_filename("box_score_advanced", season), repo_dir=repo_dir)
    if not logs_path.exists():
        raise FileNotFoundError(f"Missing game logs for {season}: {logs_path}")
    if not adv_path.exists():
        raise FileNotFoundError(f"Missing advanced box score for {season}: {adv_path}")

    logs = pd.read_csv(logs_path)
    adv = pd.read_csv(adv_path)
    return logs, adv


def build_team_games(logs: pd.DataFrame, adv: pd.DataFrame, season: str) -> pd.DataFrame:
    games = logs.copy()
    possessions = adv.copy()

    games["game_id"] = games["game_id"].map(normalize_game_id)
    possessions["game_id"] = possessions["game_id"].map(normalize_game_id)
    games["game_date"] = parse_game_dates(games["game_date"])
    games["game_type"] = games.get("game_type", "regular_season").map(normalize_game_type)

    merged = games.merge(
        possessions[["game_id", "possessions_home", "possessions_road"]],
        on="game_id",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    home = pd.DataFrame(
        {
            "season": season,
            "game_id": merged["game_id"],
            "game_date": merged["game_date"],
            "game_type": merged["game_type"],
            "team": merged["team_abbreviation_home"].astype(str).str.upper(),
            "opponent": merged["team_abbreviation_road"].astype(str).str.upper(),
            "points_for": pd.to_numeric(merged["pts_home"], errors="coerce"),
            "points_against": pd.to_numeric(merged["pts_road"], errors="coerce"),
            "off_poss": pd.to_numeric(merged["possessions_home"], errors="coerce"),
            "def_poss": pd.to_numeric(merged["possessions_road"], errors="coerce"),
            "is_home": True,
        }
    )
    road = pd.DataFrame(
        {
            "season": season,
            "game_id": merged["game_id"],
            "game_date": merged["game_date"],
            "game_type": merged["game_type"],
            "team": merged["team_abbreviation_road"].astype(str).str.upper(),
            "opponent": merged["team_abbreviation_home"].astype(str).str.upper(),
            "points_for": pd.to_numeric(merged["pts_road"], errors="coerce"),
            "points_against": pd.to_numeric(merged["pts_home"], errors="coerce"),
            "off_poss": pd.to_numeric(merged["possessions_road"], errors="coerce"),
            "def_poss": pd.to_numeric(merged["possessions_home"], errors="coerce"),
            "is_home": False,
        }
    )
    team_games = pd.concat([home, road], ignore_index=True)
    team_games = team_games.dropna(
        subset=["game_id", "game_date", "team", "opponent", "points_for", "points_against", "off_poss", "def_poss"]
    )
    team_games["is_win"] = team_games["points_for"] > team_games["points_against"]
    return team_games.sort_values(["game_date", "game_id", "team"]).reset_index(drop=True)


def regular_games(team_games: pd.DataFrame) -> pd.DataFrame:
    return team_games[~team_games["game_type"].isin(REGULAR_EXCLUDED_GAME_TYPES)].copy()


def playoff_games(team_games: pd.DataFrame) -> pd.DataFrame:
    return team_games[team_games["game_type"].isin(PLAYOFF_GAME_TYPES)].copy()


def build_regular_team_summary(reg: pd.DataFrame) -> pd.DataFrame:
    grouped = reg.groupby(["season", "team"], as_index=False).agg(
        games=("game_id", "count"),
        wins=("is_win", "sum"),
        points_for=("points_for", "sum"),
        points_against=("points_against", "sum"),
        off_poss=("off_poss", "sum"),
        def_poss=("def_poss", "sum"),
    )
    grouped["losses"] = grouped["games"] - grouped["wins"]
    grouped["win_pct"] = grouped["wins"] / grouped["games"].replace(0, pd.NA)
    grouped["regular_net_rating"] = grouped.apply(
        lambda row: net_rating(row["points_for"], row["off_poss"], row["points_against"], row["def_poss"]),
        axis=1,
    )

    opponent_ratings = grouped.set_index("team")["regular_net_rating"].to_dict()
    schedule = reg[["season", "team", "opponent"]].copy()
    schedule["opp_regular_net_rating"] = schedule["opponent"].map(opponent_ratings)
    sos = schedule.groupby(["season", "team"], as_index=False).agg(
        regular_sos=("opp_regular_net_rating", "mean"),
    )
    grouped = grouped.merge(sos, on=["season", "team"], how="left")
    grouped["regular_sos"] = grouped["regular_sos"].fillna(0.0)
    grouped["regular_adj_net_rating"] = grouped["regular_net_rating"] + grouped["regular_sos"]
    return grouped


def build_trailing_windows(reg: pd.DataFrame, summary: pd.DataFrame, window_games: int) -> pd.DataFrame:
    opponent_net = summary.set_index("team")["regular_net_rating"].to_dict()
    rows: list[dict[str, Any]] = []

    for (season, team), team_df in reg.groupby(["season", "team"]):
        ordered = team_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        if len(ordered) < window_games:
            continue

        for end_idx in range(window_games - 1, len(ordered)):
            window = ordered.iloc[end_idx - window_games + 1 : end_idx + 1]
            points_for = float(window["points_for"].sum())
            points_against = float(window["points_against"].sum())
            off_poss = float(window["off_poss"].sum())
            def_poss = float(window["def_poss"].sum())
            raw_net = net_rating(points_for, off_poss, points_against, def_poss)
            sos = float(window["opponent"].map(opponent_net).mean())
            adj_net = raw_net + sos

            rows.append(
                {
                    "season": season,
                    "team": team,
                    "window_start_game_number": int(end_idx - window_games + 2),
                    "window_end_game_number": int(end_idx + 1),
                    "window_start_date": window["game_date"].iloc[0],
                    "window_end_date": window["game_date"].iloc[-1],
                    "window_games": window_games,
                    "points_for": points_for,
                    "points_against": points_against,
                    "off_poss": off_poss,
                    "def_poss": def_poss,
                    "raw_net_rating": raw_net,
                    "sos": sos,
                    "adj_net_rating": adj_net,
                }
            )

    return pd.DataFrame(rows)


def rank_dominance_windows(
    reg: pd.DataFrame,
    windows: pd.DataFrame,
    rank_cutoff: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if windows.empty:
        return windows.copy(), pd.DataFrame()

    top_rows: list[pd.DataFrame] = []
    date_validation_rows: list[dict[str, Any]] = []

    for season, season_windows in windows.groupby("season"):
        season_dates = sorted(reg.loc[reg["season"] == season, "game_date"].dropna().unique())
        for game_date in season_dates:
            current = season_windows[season_windows["window_end_date"] <= game_date].copy()
            if current.empty:
                continue
            current = (
                current.sort_values(["team", "window_end_date", "adj_net_rating"])
                .groupby("team", as_index=False)
                .tail(1)
                .copy()
            )
            if current.empty:
                continue
            current["rank_date"] = pd.Timestamp(game_date)
            current["rank"] = current["adj_net_rating"].rank(method="min", ascending=False).astype(int)
            current["rank_dense"] = current["adj_net_rating"].rank(method="dense", ascending=False).astype(int)
            qualified = current[current["rank"] <= rank_cutoff].copy()
            if qualified.empty:
                continue

            sorted_current = current.sort_values("adj_net_rating", ascending=False).reset_index(drop=True)
            cutoff_idx = min(rank_cutoff - 1, len(sorted_current) - 1)
            cutoff_value = sorted_current["adj_net_rating"].iloc[cutoff_idx]
            extra_rows_are_ties = bool(
                len(qualified) <= rank_cutoff
                or np.allclose(
                    qualified[qualified["adj_net_rating"] <= cutoff_value]["adj_net_rating"],
                    cutoff_value,
                    rtol=0,
                    atol=1e-12,
                )
            )
            date_validation_rows.append(
                {
                    "season": season,
                    "rank_date": pd.Timestamp(game_date),
                    "rank_cutoff": int(rank_cutoff),
                    "qualified_count": int(len(qualified)),
                    "extra_rows_are_ties": extra_rows_are_ties,
                }
            )
            top_rows.append(qualified)

    if not top_rows:
        return windows.copy(), pd.DataFrame(date_validation_rows)

    top_by_date = pd.concat(top_rows, ignore_index=True)
    group_cols = [
        "season",
        "team",
        "window_start_game_number",
        "window_end_game_number",
        "window_start_date",
        "window_end_date",
    ]
    dominance_windows = (
        top_by_date.groupby(group_cols, as_index=False)
        .agg(
            first_qualifying_date=("rank_date", "min"),
            last_qualifying_date=("rank_date", "max"),
            days_at_rank_cutoff=("rank_date", "nunique"),
            best_rank=("rank", "min"),
            raw_net_rating=("raw_net_rating", "first"),
            sos=("sos", "first"),
            adj_net_rating=("adj_net_rating", "first"),
            points_for=("points_for", "first"),
            points_against=("points_against", "first"),
            off_poss=("off_poss", "first"),
            def_poss=("def_poss", "first"),
        )
        .sort_values(
            ["season", "first_qualifying_date", "best_rank", "adj_net_rating"],
            ascending=[True, True, True, False],
        )
    )

    date_validation = pd.DataFrame(date_validation_rows)
    return dominance_windows.reset_index(drop=True), date_validation


def best_window_by_team(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame(columns=["season", "team"])
    best = windows.sort_values(["season", "team", "adj_net_rating"], ascending=[True, True, False])
    best = best.groupby(["season", "team"], as_index=False).head(1).copy()
    return best.rename(
        columns={
            "window_start_date": "best_window_start_date",
            "window_end_date": "best_window_end_date",
            "raw_net_rating": "best_window_raw_net",
            "sos": "best_window_sos",
            "adj_net_rating": "best_window_adj_net",
        }
    )[
        [
            "season",
            "team",
            "best_window_start_date",
            "best_window_end_date",
            "best_window_raw_net",
            "best_window_sos",
            "best_window_adj_net",
        ]
    ]


def best_dominance_window_by_team(dominance_windows: pd.DataFrame) -> pd.DataFrame:
    if dominance_windows.empty:
        return pd.DataFrame(columns=["season", "team"])
    best = dominance_windows.sort_values(
        ["season", "team", "adj_net_rating", "days_at_rank_cutoff"],
        ascending=[True, True, False, False],
    )
    best = best.groupby(["season", "team"], as_index=False).head(1).copy()
    return best.rename(
        columns={
            "window_start_date": "dominant_start_date",
            "window_end_date": "dominant_end_date",
            "raw_net_rating": "dominant_raw_net",
            "sos": "dominant_sos",
            "adj_net_rating": "dominant_adj_net",
        }
    )[
        [
            "season",
            "team",
            "dominant_start_date",
            "dominant_end_date",
            "first_qualifying_date",
            "last_qualifying_date",
            "days_at_rank_cutoff",
            "best_rank",
            "dominant_raw_net",
            "dominant_sos",
            "dominant_adj_net",
        ]
    ]


def build_playoff_series(playoffs: pd.DataFrame, season: str) -> pd.DataFrame:
    games = playoffs.copy()
    if games.empty:
        return pd.DataFrame()
    one_row_per_game = games[games["is_home"]].copy()
    if one_row_per_game.empty:
        return pd.DataFrame()

    one_row_per_game["pair"] = one_row_per_game.apply(lambda row: team_pair(row["team"], row["opponent"]), axis=1)
    one_row_per_game["home_win"] = one_row_per_game["points_for"] > one_row_per_game["points_against"]
    one_row_per_game["id_round"] = one_row_per_game["game_id"].map(playoff_id_round)

    rows: list[dict[str, Any]] = []
    for pair, pair_games in one_row_per_game.groupby("pair"):
        teams = list(pair)
        wins = {teams[0]: 0, teams[1]: 0}
        for _, game in pair_games.iterrows():
            winner = game["team"] if bool(game["home_win"]) else game["opponent"]
            wins[str(winner)] = wins.get(str(winner), 0) + 1
        sorted_wins = sorted(wins.items(), key=lambda item: item[1], reverse=True)
        winner = sorted_wins[0][0] if sorted_wins[0][1] > sorted_wins[1][1] else None
        loser = sorted_wins[1][0] if winner else None
        id_rounds = sorted(x for x in pair_games["id_round"].dropna().unique().tolist())
        rows.append(
            {
                "season": season,
                "team_a": teams[0],
                "team_b": teams[1],
                "series_key": f"{teams[0]}-{teams[1]}",
                "start_date": pair_games["game_date"].min(),
                "end_date": pair_games["game_date"].max(),
                "games": int(len(pair_games)),
                "team_a_wins": int(wins[teams[0]]),
                "team_b_wins": int(wins[teams[1]]),
                "winner": winner,
                "loser": loser,
                "id_round": int(id_rounds[0]) if len(id_rounds) == 1 else None,
                "id_round_values": ",".join(str(x) for x in id_rounds),
            }
        )
    series = pd.DataFrame(rows).sort_values(["start_date", "series_key"]).reset_index(drop=True)
    return assign_playoff_rounds(series)


def id_rounds_are_valid(series: pd.DataFrame) -> bool:
    if series.empty or series["id_round"].isna().any():
        return False
    counts = series["id_round"].astype(int).value_counts().to_dict()
    return counts.get(1) == 8 and counts.get(2) == 4 and counts.get(3) == 2 and counts.get(4) == 1


def assign_playoff_rounds(series: pd.DataFrame) -> pd.DataFrame:
    if series.empty:
        return series
    output = series.copy()
    if id_rounds_are_valid(output):
        output["round"] = output["id_round"].astype(int)
        output["round_source"] = "game_id"
        return output.sort_values(["round", "start_date", "series_key"]).reset_index(drop=True)

    output["round"] = pd.NA
    active_teams = set(output["team_a"]).union(set(output["team_b"]))
    assigned: set[int] = set()

    for round_num in range(1, 5):
        expected_count = max(1, len(active_teams) // 2)
        candidates = output[
            ~output.index.isin(assigned)
            & output["team_a"].isin(active_teams)
            & output["team_b"].isin(active_teams)
        ].sort_values(["start_date", "series_key"])

        chosen: list[int] = []
        used_teams: set[str] = set()
        for idx, row in candidates.iterrows():
            teams = {row["team_a"], row["team_b"]}
            if teams & used_teams:
                continue
            chosen.append(int(idx))
            used_teams.update(teams)
            if len(chosen) == expected_count:
                break

        if not chosen:
            break
        output.loc[chosen, "round"] = round_num
        assigned.update(chosen)

        winners = set(output.loc[chosen, "winner"].dropna().astype(str))
        if len(winners) < max(1, len(chosen)):
            break
        active_teams = winners

    output["round_source"] = "series_reconstruction"
    return output.sort_values(["round", "start_date", "series_key"], na_position="last").reset_index(drop=True)


def build_playoff_team_results(playoffs: pd.DataFrame, series: pd.DataFrame, season: str) -> tuple[pd.DataFrame, bool]:
    teams = sorted(set(playoffs["team"].astype(str).str.upper()))
    complete = False
    champion: str | None = None

    if not series.empty and "round" in series.columns:
        finals = series[series["round"].eq(4)].copy()
        if len(finals) == 1:
            final = finals.iloc[0]
            final_has_series_winner = pd.notna(final.get("winner"))
            final_max_wins = max(int(final["team_a_wins"]), int(final["team_b_wins"]))
            if final_has_series_winner and final_max_wins >= 4:
                champion = str(final["winner"])
                complete = True

    rows: list[dict[str, Any]] = []
    for team in teams:
        team_series = series[(series["team_a"].eq(team)) | (series["team_b"].eq(team))].copy()
        round_reached = int(team_series["round"].max()) if not team_series.empty and team_series["round"].notna().any() else 0
        rows.append(
            {
                "season": season,
                "team": team,
                "playoff_team": True,
                "round_reached": round_reached,
                "conference_finals_or_better": round_reached >= 3,
                "finals": round_reached >= 4,
                "champion": bool(champion and team == champion),
                "season_complete": complete,
            }
        )
    return pd.DataFrame(rows), complete


def summarize_outcomes(team_dataset: pd.DataFrame) -> pd.DataFrame:
    complete = team_dataset[team_dataset["season_complete"]].copy()
    if complete.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []

    for label, subset in [("all_complete_playoff_teams", complete)]:
        rows.extend(outcome_rows(label, subset))

    for dominant_peak, subset in complete.groupby("dominant_peak"):
        label = "dominant_peak" if bool(dominant_peak) else "non_dominant"
        rows.extend(outcome_rows(label, subset))

    complete["win_pct_band"] = pd.cut(
        complete["win_pct"],
        bins=WIN_PCT_BINS,
        labels=WIN_PCT_LABELS,
        right=False,
    )
    for (band, dominant_peak), subset in complete.groupby(["win_pct_band", "dominant_peak"], observed=False):
        if subset.empty:
            continue
        label = f"{band}_{'dominant' if bool(dominant_peak) else 'non_dominant'}"
        rows.extend(outcome_rows(label, subset))

    return pd.DataFrame(rows)


def outcome_rows(label: str, subset: pd.DataFrame) -> list[dict[str, Any]]:
    if subset.empty:
        return []
    return [
        {
            "group": label,
            "teams": int(len(subset)),
            "avg_win_pct": float(subset["win_pct"].mean()),
            "avg_best_window_adj_net": float(subset["best_window_adj_net"].mean()),
            "conference_finals_or_better_rate": float(subset["conference_finals_or_better"].mean()),
            "finals_rate": float(subset["finals"].mean()),
            "champion_rate": float(subset["champion"].mean()),
        }
    ]


def fit_logistic_model(df: pd.DataFrame, feature_cols: list[str], label: str) -> dict[str, Any]:
    clean = df.dropna(subset=feature_cols + ["conference_finals_or_better"]).copy()
    if clean.empty or clean["conference_finals_or_better"].nunique() < 2:
        return {"model": label, "error": "Insufficient outcome variation"}

    x = clean[feature_cols].astype(float).to_numpy()
    y = clean["conference_finals_or_better"].astype(int).to_numpy()
    model = LogisticRegression(C=1e9, solver="lbfgs", max_iter=10000)
    model.fit(x, y)
    prob = model.predict_proba(x)[:, 1]
    auc = roc_auc_score(y, prob) if len(np.unique(y)) > 1 else float("nan")

    coefficients = {
        feature: {
            "coef": float(coef),
            "odds_ratio": float(math.exp(coef)),
        }
        for feature, coef in zip(feature_cols, model.coef_[0])
    }
    return {
        "model": label,
        "n": int(len(clean)),
        "positive_rate": float(y.mean()),
        "intercept": float(model.intercept_[0]),
        "features": coefficients,
        "auc": float(auc),
        "log_loss": float(log_loss(y, prob)),
        "mean_predicted_probability": float(prob.mean()),
    }


def build_matching_summary(df: pd.DataFrame, caliper: float = MATCH_WIN_PCT_CALIPER) -> tuple[pd.DataFrame, dict[str, Any]]:
    complete = df[df["season_complete"]].copy()
    dominant = complete[complete["dominant_peak"]].sort_values(["season", "win_pct", "team"]).copy()
    controls = complete[~complete["dominant_peak"]].sort_values(["season", "win_pct", "team"]).copy()

    matched_rows: list[dict[str, Any]] = []

    for _, dom in dominant.iterrows():
        available_controls = controls.copy()
        if available_controls.empty:
            continue
        available_controls["win_pct_gap"] = (available_controls["win_pct"] - dom["win_pct"]).abs()
        available_controls = available_controls[available_controls["win_pct_gap"] <= caliper].copy()
        if available_controls.empty:
            continue
        control = available_controls.sort_values(["win_pct_gap", "season", "team"]).iloc[0]
        matched_rows.append(
            {
                "season": dom["season"],
                "dominant_team": dom["team"],
                "dominant_win_pct": dom["win_pct"],
                "dominant_cf_or_better": bool(dom["conference_finals_or_better"]),
                "dominant_round_reached": int(dom["round_reached"]),
                "control_season": control["season"],
                "control_team": control["team"],
                "control_win_pct": control["win_pct"],
                "control_cf_or_better": bool(control["conference_finals_or_better"]),
                "control_round_reached": int(control["round_reached"]),
                "win_pct_gap": float(control["win_pct_gap"]),
            }
        )

    matched = pd.DataFrame(matched_rows)
    if matched.empty:
        return matched, {"matched_pairs": 0}

    summary = {
        "matched_pairs": int(len(matched)),
        "unmatched_dominant_teams": int(len(dominant) - len(matched)),
        "win_pct_caliper": float(caliper),
        "avg_abs_win_pct_gap": float(matched["win_pct_gap"].mean()),
        "median_abs_win_pct_gap": float(matched["win_pct_gap"].median()),
        "max_abs_win_pct_gap": float(matched["win_pct_gap"].max()),
        "dominant_cf_or_better_rate": float(matched["dominant_cf_or_better"].mean()),
        "control_cf_or_better_rate": float(matched["control_cf_or_better"].mean()),
        "rate_difference": float(matched["dominant_cf_or_better"].mean() - matched["control_cf_or_better"].mean()),
    }
    return matched, summary


def markdown_table(df: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    if df.empty:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for _, row in df[columns].iterrows():
        lines.append("| " + " | ".join(fmt(row[col], digits=digits) for col in columns) + " |")
    return "\n".join(lines)


def write_model_report(
    output_dir: Path,
    team_dataset: pd.DataFrame,
    outcome_summary: pd.DataFrame,
    model_results: list[dict[str, Any]],
    matching_summary: dict[str, Any],
    validation: dict[str, Any],
    window_games: int,
    rank_cutoff: int,
) -> None:
    complete = team_dataset[team_dataset["season_complete"]].copy()
    incomplete_seasons = sorted(team_dataset.loc[~team_dataset["season_complete"], "season"].unique().tolist())

    lines: list[str] = [
        "# Playoff Dominance Research Results",
        "",
        (
            "Dominance is defined as ranking "
            f"#{rank_cutoff} or better in trailing {window_games}-game opponent-adjusted net rating "
            "on at least one regular-season game date."
        ),
        "",
        "## Sample",
        "",
        f"- Seasons loaded: {team_dataset['season'].nunique()}",
        f"- Completed seasons in model sample: {complete['season'].nunique()}",
        f"- Playoff team-seasons in model sample: {len(complete)}",
        f"- Incomplete seasons excluded from model fitting: {', '.join(incomplete_seasons) if incomplete_seasons else 'none'}",
        "",
        "## Outcome Summary",
        "",
        markdown_table(
            outcome_summary,
            [
                "group",
                "teams",
                "avg_win_pct",
                "avg_best_window_adj_net",
                "conference_finals_or_better_rate",
                "finals_rate",
                "champion_rate",
            ],
        ),
        "",
        "## Logistic Models",
        "",
    ]

    for result in model_results:
        lines.append(f"### {result['model']}")
        if "error" in result:
            lines.append("")
            lines.append(result["error"])
            lines.append("")
            continue
        lines.extend(
            [
                "",
                f"- n: {result['n']}",
                f"- positive rate: {fmt(result['positive_rate'])}",
                f"- AUC: {fmt(result['auc'])}",
                f"- log loss: {fmt(result['log_loss'])}",
                "",
                "| feature | coefficient | odds ratio |",
                "| --- | --- | --- |",
            ]
        )
        for feature, values in result["features"].items():
            lines.append(f"| {feature} | {fmt(values['coef'])} | {fmt(values['odds_ratio'])} |")
        lines.append("")

    lines.extend(
        [
            "## Matching Check",
            "",
            f"- Matched pairs: {matching_summary.get('matched_pairs', 0)}",
            f"- Unmatched dominant teams: {matching_summary.get('unmatched_dominant_teams', 0)}",
            f"- Win-pct caliper: {fmt(matching_summary.get('win_pct_caliper'))}",
            f"- Average absolute win-pct gap: {fmt(matching_summary.get('avg_abs_win_pct_gap'))}",
            f"- Median absolute win-pct gap: {fmt(matching_summary.get('median_abs_win_pct_gap'))}",
            f"- Maximum absolute win-pct gap: {fmt(matching_summary.get('max_abs_win_pct_gap'))}",
            f"- Dominant-team conference-finals-or-better rate: {fmt(matching_summary.get('dominant_cf_or_better_rate'))}",
            f"- Control-team conference-finals-or-better rate: {fmt(matching_summary.get('control_cf_or_better_rate'))}",
            f"- Rate difference: {fmt(matching_summary.get('rate_difference'))}",
            "",
            "## Validation",
            "",
            "```json",
            json.dumps(validation, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )

    (output_dir / "model_results.md").write_text("\n".join(lines), encoding="utf-8")


def validate_outputs(
    team_dataset: pd.DataFrame,
    dominance_windows: pd.DataFrame,
    date_validation: pd.DataFrame,
    series_all: pd.DataFrame,
) -> dict[str, Any]:
    complete = team_dataset[team_dataset["season_complete"]].copy()
    playoff_counts = team_dataset.groupby("season")["team"].nunique().to_dict()
    unexpected_playoff_counts = {
        season: int(count)
        for season, count in playoff_counts.items()
        if count != 16 and season in set(complete["season"])
    }

    dominant_keys = set(
        team_dataset.loc[team_dataset["dominant_peak"], ["season", "team"]].apply(tuple, axis=1).tolist()
    )
    window_keys = set(dominance_windows[["season", "team"]].drop_duplicates().apply(tuple, axis=1).tolist())
    dominant_without_window = sorted([f"{season}:{team}" for season, team in dominant_keys - window_keys])

    invalid_qualified_dates = []
    if not date_validation.empty:
        invalid_dates = date_validation[
            (date_validation["qualified_count"] > date_validation["rank_cutoff"])
            & (~date_validation["extra_rows_are_ties"])
        ]
        invalid_qualified_dates = [
            f"{row.season}:{pd.Timestamp(row.rank_date).date()} count={int(row.qualified_count)}"
            for row in invalid_dates.itertuples(index=False)
        ]

    completed_round_counts = {}
    invalid_completed_rounds = {}
    for season, season_series in series_all.groupby("season"):
        if season not in set(complete["season"]):
            continue
        counts = season_series["round"].value_counts().to_dict()
        completed_round_counts[season] = {str(int(k)): int(v) for k, v in counts.items() if pd.notna(k)}
        expected = {1: 8, 2: 4, 3: 2, 4: 1}
        if any(counts.get(r, 0) != expected_count for r, expected_count in expected.items()):
            invalid_completed_rounds[season] = completed_round_counts[season]

    champions = complete[complete["champion"]].groupby("season")["team"].nunique().to_dict()
    invalid_champion_counts = {
        season: int(champions.get(season, 0))
        for season in sorted(complete["season"].unique())
        if int(champions.get(season, 0)) != 1
    }

    distinct_dominant = (
        team_dataset.groupby("season")["dominant_peak"]
        .sum()
        .astype(int)
        .reset_index(name="distinct_dominant_playoff_teams")
    )

    return {
        "playoff_team_counts": {str(k): int(v) for k, v in playoff_counts.items()},
        "unexpected_completed_playoff_counts": unexpected_playoff_counts,
        "dominant_without_window": dominant_without_window,
        "invalid_qualified_dates": invalid_qualified_dates[:20],
        "invalid_qualified_dates_total": int(len(invalid_qualified_dates)),
        "completed_round_counts": completed_round_counts,
        "invalid_completed_rounds": invalid_completed_rounds,
        "invalid_champion_counts": invalid_champion_counts,
        "distinct_dominant_playoff_teams_by_season": dict(
            zip(distinct_dominant["season"], distinct_dominant["distinct_dominant_playoff_teams"])
        ),
    }


def write_outputs(
    config: AnalysisConfig,
    team_dataset: pd.DataFrame,
    dominance_windows: pd.DataFrame,
    outcome_summary: pd.DataFrame,
    season_summary: pd.DataFrame,
    matched_pairs: pd.DataFrame,
    model_results: list[dict[str, Any]],
    matching_summary: dict[str, Any],
    validation: dict[str, Any],
) -> None:
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    date_cols = [
        "best_window_start_date",
        "best_window_end_date",
        "dominant_start_date",
        "dominant_end_date",
        "first_qualifying_date",
        "last_qualifying_date",
    ]
    team_out = team_dataset.copy()
    for col in date_cols:
        if col in team_out.columns:
            team_out[col] = pd.to_datetime(team_out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    team_out.to_csv(output_dir / "team_season_playoff_dominance.csv", index=False)

    windows_out = dominance_windows.copy()
    for col in ["window_start_date", "window_end_date", "first_qualifying_date", "last_qualifying_date"]:
        if col in windows_out.columns:
            windows_out[col] = pd.to_datetime(windows_out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    windows_out.to_csv(output_dir / "dominance_windows.csv", index=False)

    season_summary.to_csv(output_dir / "dominance_summary_by_season.csv", index=False)
    outcome_summary.to_csv(output_dir / "dominance_outcome_summary.csv", index=False)
    matched_pairs.to_csv(output_dir / "matched_pairs.csv", index=False)
    (output_dir / "model_results.json").write_text(json.dumps(model_results, indent=2), encoding="utf-8")
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True), encoding="utf-8")
    write_model_report(
        output_dir,
        team_dataset,
        outcome_summary,
        model_results,
        matching_summary,
        validation,
        config.window_games,
        config.rank_cutoff,
    )


def build_season_summary(team_dataset: pd.DataFrame, dominance_windows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_dominant = (
        dominance_windows[["season", "team"]].drop_duplicates()
        if not dominance_windows.empty
        else pd.DataFrame(columns=["season", "team"])
    )
    for season, season_df in team_dataset.groupby("season"):
        dominant = season_df[season_df["dominant_peak"]].copy()
        season_all_dominant = all_dominant[all_dominant["season"].eq(season)].copy()
        rows.append(
            {
                "season": season,
                "season_complete": bool(season_df["season_complete"].all()),
                "playoff_teams": int(len(season_df)),
                "dominant_teams_total": int(len(season_all_dominant)),
                "dominant_teams_all": ", ".join(sorted(season_all_dominant["team"].tolist())),
                "dominant_playoff_teams": int(len(dominant)),
                "dominant_teams": ", ".join(dominant.sort_values("dominant_adj_net", ascending=False)["team"].tolist()),
                "dominant_cf_or_better": int(dominant["conference_finals_or_better"].sum()) if not dominant.empty else 0,
                "dominant_finals": int(dominant["finals"].sum()) if not dominant.empty else 0,
                "dominant_champions": int(dominant["champion"].sum()) if not dominant.empty else 0,
            }
        )
    return pd.DataFrame(rows)


def prepare_model_frame(team_dataset: pd.DataFrame) -> pd.DataFrame:
    frame = team_dataset[team_dataset["season_complete"]].copy()
    frame["dominant_peak_numeric"] = frame["dominant_peak"].astype(int)
    frame["win_pct_per_10_points"] = frame["win_pct"] * 10.0
    frame["best_window_adj_net_per_5"] = frame["best_window_adj_net"] / 5.0
    return frame


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    all_regular: list[pd.DataFrame] = []
    all_team_summaries: list[pd.DataFrame] = []
    all_windows: list[pd.DataFrame] = []
    all_dominance_windows: list[pd.DataFrame] = []
    all_date_validation: list[pd.DataFrame] = []
    all_playoff_results: list[pd.DataFrame] = []
    all_series: list[pd.DataFrame] = []

    for season in config.seasons:
        print(f"Processing {season}...")
        logs, adv = read_season_frames(season, config.repo_dir)
        team_games = build_team_games(logs, adv, season)
        if team_games.empty:
            print(f"  skipped {season}: no merged games")
            continue

        reg = regular_games(team_games)
        playoffs = playoff_games(team_games)
        if reg.empty or playoffs.empty:
            print(f"  skipped {season}: missing regular or playoff games")
            continue

        summary = build_regular_team_summary(reg)
        windows = build_trailing_windows(reg, summary, config.window_games)
        dominance_windows, date_validation = rank_dominance_windows(reg, windows, config.rank_cutoff)
        series = build_playoff_series(playoffs, season)
        playoff_results, _ = build_playoff_team_results(playoffs, series, season)

        all_regular.append(reg)
        all_team_summaries.append(summary)
        all_windows.append(windows)
        all_dominance_windows.append(dominance_windows)
        all_date_validation.append(date_validation)
        all_playoff_results.append(playoff_results)
        all_series.append(series)

    if not all_playoff_results:
        raise RuntimeError("No playoff results were generated")

    team_summary = pd.concat(all_team_summaries, ignore_index=True)
    windows = pd.concat(all_windows, ignore_index=True) if all_windows else pd.DataFrame()
    dominance_windows = (
        pd.concat(all_dominance_windows, ignore_index=True) if all_dominance_windows else pd.DataFrame()
    )
    date_validation = pd.concat(all_date_validation, ignore_index=True) if all_date_validation else pd.DataFrame()
    playoff_results = pd.concat(all_playoff_results, ignore_index=True)
    series_all = pd.concat(all_series, ignore_index=True) if all_series else pd.DataFrame()

    best_windows = best_window_by_team(windows)
    best_dominance = best_dominance_window_by_team(dominance_windows)

    team_dataset = playoff_results.merge(
        team_summary[
            [
                "season",
                "team",
                "games",
                "wins",
                "losses",
                "win_pct",
                "regular_net_rating",
                "regular_sos",
                "regular_adj_net_rating",
            ]
        ],
        on=["season", "team"],
        how="left",
    )
    team_dataset = team_dataset.merge(best_windows, on=["season", "team"], how="left")
    team_dataset = team_dataset.merge(best_dominance, on=["season", "team"], how="left")
    team_dataset["dominant_peak"] = team_dataset["dominant_adj_net"].notna()

    ordered_cols = [
        "season",
        "team",
        "season_complete",
        "playoff_team",
        "round_reached",
        "conference_finals_or_better",
        "finals",
        "champion",
        "games",
        "wins",
        "losses",
        "win_pct",
        "regular_net_rating",
        "regular_sos",
        "regular_adj_net_rating",
        "best_window_start_date",
        "best_window_end_date",
        "best_window_raw_net",
        "best_window_sos",
        "best_window_adj_net",
        "dominant_peak",
        "dominant_start_date",
        "dominant_end_date",
        "first_qualifying_date",
        "last_qualifying_date",
        "days_at_rank_cutoff",
        "best_rank",
        "dominant_raw_net",
        "dominant_sos",
        "dominant_adj_net",
    ]
    for col in ordered_cols:
        if col not in team_dataset.columns:
            team_dataset[col] = pd.NA
    team_dataset = team_dataset[ordered_cols].sort_values(["season", "round_reached", "team"], ascending=[True, False, True])

    outcome_summary = summarize_outcomes(team_dataset)
    season_summary = build_season_summary(team_dataset, dominance_windows)
    model_frame = prepare_model_frame(team_dataset)
    model_results = [
        fit_logistic_model(
            model_frame,
            ["dominant_peak_numeric", "win_pct_per_10_points"],
            "Conference finals+ ~ dominant_peak + win_pct",
        ),
        fit_logistic_model(
            model_frame,
            ["best_window_adj_net_per_5", "win_pct_per_10_points"],
            "Conference finals+ ~ best_window_adj_net + win_pct",
        ),
    ]
    matched_pairs, matching_summary = build_matching_summary(team_dataset)
    validation = validate_outputs(team_dataset, dominance_windows, date_validation, series_all)
    write_outputs(
        config=config,
        team_dataset=team_dataset,
        dominance_windows=dominance_windows,
        outcome_summary=outcome_summary,
        season_summary=season_summary,
        matched_pairs=matched_pairs,
        model_results=model_results,
        matching_summary=matching_summary,
        validation=validation,
    )

    return {
        "team_dataset": team_dataset,
        "dominance_windows": dominance_windows,
        "outcome_summary": outcome_summary,
        "season_summary": season_summary,
        "matched_pairs": matched_pairs,
        "model_results": model_results,
        "matching_summary": matching_summary,
        "validation": validation,
    }


def main() -> None:
    config = parse_args()
    results = run_analysis(config)
    validation = results["validation"]
    print("")
    print(f"Wrote outputs to {config.output_dir}")
    print(f"Playoff team-seasons: {len(results['team_dataset'])}")
    print(f"Dominance windows: {len(results['dominance_windows'])}")
    print(f"Invalid qualified dates: {validation['invalid_qualified_dates_total']}")
    if validation["unexpected_completed_playoff_counts"]:
        print(f"Unexpected completed-season playoff counts: {validation['unexpected_completed_playoff_counts']}")
    if validation["invalid_champion_counts"]:
        print(f"Invalid champion counts: {validation['invalid_champion_counts']}")


if __name__ == "__main__":
    main()
