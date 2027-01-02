import pandas as pd
from typing import Dict, Any, Optional, Tuple

FACTOR_NAME_MAP = {
    "efg": "eFG%",
    "tov": "TOV%",
    "ball_handling": "Ball Handling",
    "oreb": "OREB%",
    "ft_rate": "FT Rate",
}

EIGHT_FACTOR_NAMES = {
    "home_efg": "Home eFG%",
    "home_tov": "Home TOV%",
    "home_oreb": "Home OREB%",
    "home_ft_rate": "Home FT Rate",
    "away_efg": "Away eFG%",
    "away_tov": "Away TOV%",
    "away_oreb": "Away OREB%",
    "away_ft_rate": "Away FT Rate",
}

# Model coefficient keys -> internal factor keys
MODEL_FACTOR_MAP = {
    "shooting": "efg",
    "ball_handling": "ball_handling",
    "orebounding": "oreb",
    "free_throws": "ft_rate",
}

def compute_four_factors(team_row: Dict, opponent_row: Dict, possessions: Optional[float] = None) -> Dict[str, float]:
    fgm = team_row.get("fgm", 0) or 0
    fga = team_row.get("fga", 0) or 0
    fg3m = team_row.get("fg3m", 0) or 0
    ftm = team_row.get("ftm", 0) or 0
    oreb = team_row.get("oreb", 0) or 0
    tov = team_row.get("tov", 0) or 0

    opp_dreb = opponent_row.get("dreb", 0) or 0

    efg = (fgm + 0.5 * fg3m) / fga * 100 if fga > 0 else 0
    tov_pct = tov / possessions * 100 if possessions and possessions > 0 else 0
    ball_handling = 100 - tov_pct
    oreb_pct = oreb / (oreb + opp_dreb) * 100 if (oreb + opp_dreb) > 0 else 0
    ft_rate = ftm / fga * 100 if fga > 0 else 0

    return {
        "efg": round(efg, 2),
        "tov": round(tov_pct, 2),
        "ball_handling": round(ball_handling, 2),
        "oreb": round(oreb_pct, 2),
        "ft_rate": round(ft_rate, 2),
    }

def compute_game_ratings(
    team_row: Dict,
    opponent_row: Dict,
    actual_possessions: Optional[float] = None,
    opp_actual_possessions: Optional[float] = None,
    actual_minutes: Optional[int] = None,
) -> Dict[str, float]:
    pts = team_row.get("pts", 0) or 0
    opp_pts = opponent_row.get("pts", 0) or 0

    team_poss = actual_possessions if actual_possessions and actual_possessions > 0 else 0
    opp_poss = opp_actual_possessions if opp_actual_possessions and opp_actual_possessions > 0 else 0

    off_rating = pts / team_poss * 100 if team_poss > 0 else 0
    def_rating = opp_pts / opp_poss * 100 if opp_poss > 0 else 0

    # Calculate Pace if actual minutes available
    # Pace = avg possessions * (48 / actual game minutes)
    pace = None
    if actual_minutes is not None and actual_minutes > 0:
        actual_game_minutes = actual_minutes / 5  # Convert team minutes to game minutes
        avg_poss = (team_poss + opp_poss) / 2
        pace = avg_poss * (48 / actual_game_minutes)
        pace = round(pace, 1)

    return {
        "offensive_rating": round(off_rating, 2),
        "defensive_rating": round(def_rating, 2),
        "net_rating": round(off_rating - def_rating, 2),
        "possessions": round(team_poss, 1),
        "pace": pace,
    }


def _estimated_team_possessions(df: pd.DataFrame) -> pd.Series:
    return df["fga"] + 0.32 * df["fta"] - df["oreb"] + df["tov"]


def _estimated_opp_possessions(df: pd.DataFrame) -> pd.Series:
    return df["opp_fga"] + 0.32 * df["opp_fta"] - df["opp_oreb"] + df["opp_tov"]


def _resolve_team_possessions(df: pd.DataFrame) -> pd.Series:
    estimated = _estimated_team_possessions(df)
    if "actual_poss" in df.columns:
        actual = pd.to_numeric(df["actual_poss"], errors="coerce")
        return actual.where(actual > 0, estimated)
    return estimated


def _resolve_opp_possessions(df: pd.DataFrame) -> pd.Series:
    estimated = _estimated_opp_possessions(df)
    if "opp_actual_poss" in df.columns:
        actual = pd.to_numeric(df["opp_actual_poss"], errors="coerce")
        return actual.where(actual > 0, estimated)
    return estimated


def compute_factor_differentials(home_factors: Dict, away_factors: Dict) -> Dict[str, float]:
    differentials = {}
    for key in home_factors:
        home_val = home_factors.get(key, 0)
        away_val = away_factors.get(key, 0)
        differentials[key] = round(home_val - away_val, 2)
    return differentials

def compute_decomposition(
    differentials: Dict[str, float],
    model: Dict,
    factor_type: str,
    home_factors: Optional[Dict] = None,
    away_factors: Optional[Dict] = None,
    league_averages: Optional[Dict] = None
) -> Dict[str, Any]:
    if factor_type == "four_factors":
        model_data = model.get("four_factors", {})
        coefficients = model_data.get("coefficients", {})
        intercept = model_data.get("intercept", 0)
        model_league_avgs = model_data.get("league_averages", {}) or {}
        model_factor_ranges = model_data.get("factor_ranges", {}) or {}

        contributions = {}
        total_contribution = intercept

        # Iterate over model keys to internal keys
        for model_key, internal_key in MODEL_FACTOR_MAP.items():
            if model_key not in coefficients:
                raise ValueError(f"Missing model factor: {model_key}")

            coef = coefficients[model_key]
            diff_pct = differentials.get(internal_key, 0)
            diff = diff_pct / 100.0
            contribution = coef * diff

            contributions[model_key] = round(contribution, 2)
            total_contribution += contribution

        # Convert league averages to percentage scale
        league_avgs_out: Dict[str, float] = {}
        for k, v in model_league_avgs.items():
            vv = float(v or 0)
            if 0 <= vv <= 1.5:
                vv *= 100.0
            league_avgs_out[k] = round(vv, 2)

        # Convert factor ranges to percentage scale
        factor_ranges_out: Dict[str, Dict[str, float]] = {}
        for k, v in model_factor_ranges.items():
            if isinstance(v, dict):
                q1 = float(v.get("q1", 0) or 0)
                q3 = float(v.get("q3", 0) or 0)
                # Convert from proportion to percentage if needed
                if 0 <= q1 <= 1.5:
                    q1 *= 100.0
                if 0 <= q3 <= 1.5:
                    q3 *= 100.0
                factor_ranges_out[k] = {"q1": round(q1, 2), "q3": round(q3, 2)}

        return {
            "factor_type": "four_factors",
            "contributions": contributions,
            "intercept": round(intercept, 2),
            "predicted_rating_diff": round(total_contribution, 2),
            "differentials": {k: v for k, v in differentials.items() if k in MODEL_FACTOR_MAP.values()},
            "league_averages": league_avgs_out,
            "factor_ranges": factor_ranges_out,
        }

    elif factor_type == "eight_factors":
        # Symmetrical-coefficient eight-factors mode:
        # Break prediction into HOME and ROAD contributions by centering on league averages.
        # Uses the same coefficients as four_factors, just applies them differently.
        #
        # home_contribution = coef * (home_value - league_avg)
        # road_contribution = coef * (road_value - league_avg)
        # predicted = intercept + sum(home_contribution) - sum(road_contribution)

        # Use four_factors coefficients for both modes
        model_data = model.get("four_factors", {})
        coefficients = model_data.get("coefficients", {})
        intercept = model_data.get("intercept", 0)
        model_league_avgs = model_data.get("league_averages", {}) or {}
        model_factor_ranges = model_data.get("factor_ranges", {}) or {}

        if home_factors is None or away_factors is None:
            raise ValueError("Eight factors requires home_factors and away_factors")

        model_to_internal = MODEL_FACTOR_MAP

        model_to_league_key = {
            "shooting": "efg",
            "ball_handling": "ball_handling",
            "orebounding": "oreb_pct",
            "free_throws": "ft_rate",
        }

        contributions: Dict[str, float] = {}
        factor_values: Dict[str, float] = {}
        total_home = 0.0
        total_road = 0.0

        for model_factor, internal_key in model_to_internal.items():
            if model_factor not in coefficients:
                raise ValueError(f"Missing model factor: {model_factor}")

            coef = float(coefficients[model_factor])

            home_val = float(home_factors.get(internal_key, 0) or 0)
            road_val = float(away_factors.get(internal_key, 0) or 0)

            league_key = model_to_league_key.get(model_factor)
            league_avg = float(model_league_avgs.get(league_key, 0) or 0)

            # Convert league averages from proportion scale (0-1) to percent scale (0-100)
            # to match compute_four_factors output.
            if 0 <= league_avg <= 1.5:
                league_avg *= 100.0

            home_centered = (home_val - league_avg) / 100.0
            road_centered = (road_val - league_avg) / 100.0

            home_contrib = coef * home_centered
            road_contrib = coef * road_centered

            contributions[f"home_{model_factor}"] = round(home_contrib, 2)
            # Negate road contribution for display: positive = helps home team (green),
            # negative = hurts home team (red). Since road contrib is subtracted in prediction,
            # a positive road_contrib hurts home margin, so we negate for intuitive display.
            contributions[f"road_{model_factor}"] = round(-road_contrib, 2)

            factor_values[f"home_{model_factor}"] = round(home_val, 2)
            factor_values[f"road_{model_factor}"] = round(road_val, 2)

            total_home += home_contrib
            total_road += road_contrib

        predicted = float(intercept) + total_home - total_road

        league_avgs_out: Dict[str, float] = {}
        for k, v in model_league_avgs.items():
            vv = float(v or 0)
            if 0 <= vv <= 1.5:
                vv *= 100.0
            league_avgs_out[k] = round(vv, 2)

        # Convert factor ranges to percentage scale
        factor_ranges_out: Dict[str, Dict[str, float]] = {}
        for k, v in model_factor_ranges.items():
            if isinstance(v, dict):
                q1 = float(v.get("q1", 0) or 0)
                q3 = float(v.get("q3", 0) or 0)
                # Convert from proportion to percentage if needed
                if 0 <= q1 <= 1.5:
                    q1 *= 100.0
                if 0 <= q3 <= 1.5:
                    q3 *= 100.0
                factor_ranges_out[k] = {"q1": round(q1, 2), "q3": round(q3, 2)}

        return {
            "factor_type": "eight_factors",
            "contributions": contributions,
            "intercept": round(float(intercept), 2),
            "predicted_rating_diff": round(predicted, 2),
            "factor_values": factor_values,
            "league_averages": league_avgs_out,
            "factor_ranges": factor_ranges_out,
        }

    else:
        raise ValueError(f"Unknown factor type: {factor_type}")

def compute_league_aggregates(
    df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
) -> pd.DataFrame:
    filtered_df = _apply_league_filters(
        df=df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )

    agg_cols = {
        "fgm": "sum",
        "fga": "sum",
        "fg3m": "sum",
        "fg3a": "sum",
        "ftm": "sum",
        "fta": "sum",
        "oreb": "sum",
        "dreb": "sum",
        "tov": "sum",
        "pts": "sum",
        "opp_fgm": "sum",
        "opp_fga": "sum",
        "opp_fg3m": "sum",
        "opp_fg3a": "sum",
        "opp_ftm": "sum",
        "opp_fta": "sum",
        "opp_oreb": "sum",
        "opp_dreb": "sum",
        "opp_tov": "sum",
        "opp_pts": "sum",
        "game_id": "count",
    }

    # Add actual possessions to aggregation if available
    if "actual_poss" in filtered_df.columns:
        agg_cols["actual_poss"] = "sum"
    if "opp_actual_poss" in filtered_df.columns:
        agg_cols["opp_actual_poss"] = "sum"
    if "actual_minutes" in filtered_df.columns:
        agg_cols["actual_minutes"] = "sum"
    if "opp_actual_minutes" in filtered_df.columns:
        agg_cols["opp_actual_minutes"] = "sum"

    team_stats = filtered_df.groupby("team").agg(agg_cols).reset_index()
    team_stats = team_stats.rename(columns={"game_id": "games"})

    team_stats["fg_pct"] = (team_stats["fgm"] / team_stats["fga"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["fg3_pct"] = (team_stats["fg3m"] / team_stats["fg3a"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["ft_pct"] = (team_stats["ftm"] / team_stats["fta"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["efg_pct"] = ((team_stats["fgm"] + 0.5 * team_stats["fg3m"]) / team_stats["fga"].replace(0, pd.NA) * 100).fillna(0).round(1)
    fg2m = team_stats["fgm"] - team_stats["fg3m"]
    fg2a = team_stats["fga"] - team_stats["fg3a"]
    team_stats["fg2_pct"] = (fg2m / fg2a.replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["fg3a_rate"] = (team_stats["fg3a"] / team_stats["fga"].replace(0, pd.NA) * 100).fillna(0).round(1)

    team_stats["reb"] = team_stats["oreb"] + team_stats["dreb"]
    team_stats["opp_reb"] = team_stats["opp_oreb"] + team_stats["opp_dreb"]

    team_stats["oreb_pct"] = (team_stats["oreb"] / (team_stats["oreb"] + team_stats["opp_dreb"]) * 100).round(1)
    team_stats["dreb_pct"] = (team_stats["dreb"] / (team_stats["dreb"] + team_stats["opp_oreb"]) * 100).round(1)

    team_stats["possessions"] = _resolve_team_possessions(team_stats).round(1)
    team_stats["opp_possessions"] = _resolve_opp_possessions(team_stats).round(1)

    team_stats["tov_pct"] = (
        team_stats["tov"] / team_stats["possessions"].replace(0, pd.NA) * 100
    ).fillna(0).round(1)
    team_stats["ball_handling"] = (100 - team_stats["tov_pct"]).round(1)

    team_stats["ft_rate"] = (team_stats["ftm"] / team_stats["fga"] * 100).round(1)

    off_rating = (team_stats["pts"] / team_stats["possessions"].replace(0, pd.NA) * 100).fillna(0)
    def_rating = (team_stats["opp_pts"] / team_stats["opp_possessions"].replace(0, pd.NA) * 100).fillna(0)
    team_stats["off_rating"] = off_rating.round(1)
    team_stats["def_rating"] = def_rating.round(1)
    # Subtract first, then round: rounded ratings can give a net rating that is off by 0.1.
    team_stats["net_rating"] = (off_rating - def_rating).round(1)

    team_stats["ppg"] = (team_stats["pts"] / team_stats["games"]).round(1)
    team_stats["opp_ppg"] = (team_stats["opp_pts"] / team_stats["games"]).round(1)

    team_stats["opp_efg_pct"] = ((team_stats["opp_fgm"] + 0.5 * team_stats["opp_fg3m"]) / team_stats["opp_fga"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["opp_ft_pct"] = (team_stats["opp_ftm"] / team_stats["opp_fta"].replace(0, pd.NA) * 100).fillna(0).round(1)
    opp_fg2m = team_stats["opp_fgm"] - team_stats["opp_fg3m"]
    opp_fg2a = team_stats["opp_fga"] - team_stats["opp_fg3a"]
    team_stats["opp_fg2_pct"] = (opp_fg2m / opp_fg2a.replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["opp_fg3_pct"] = (team_stats["opp_fg3m"] / team_stats["opp_fg3a"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["opp_fg3a_rate"] = (team_stats["opp_fg3a"] / team_stats["opp_fga"].replace(0, pd.NA) * 100).fillna(0).round(1)
    team_stats["opp_tov_pct"] = (
        team_stats["opp_tov"] / team_stats["opp_possessions"].replace(0, pd.NA) * 100
    ).fillna(0).round(1)
    team_stats["opp_ball_handling"] = (100 - team_stats["opp_tov_pct"]).round(1)
    team_stats["opp_ft_rate"] = (team_stats["opp_ftm"] / team_stats["opp_fga"] * 100).round(1)
    # Opponent OREB% = 100 - your DREB% (since DREB% + Opp OREB% = 100 for the same rebound pool)
    team_stats["opp_oreb_pct"] = (100 - team_stats["dreb_pct"]).round(1)

    # Determine wins/losses from points (wl column may be missing for road games)
    filtered_df = filtered_df.copy()
    filtered_df["is_win"] = filtered_df["pts"] > filtered_df["opp_pts"]
    wins = filtered_df[filtered_df["is_win"]].groupby("team").size().reset_index(name="wins")
    team_stats = team_stats.merge(wins, on="team", how="left")
    team_stats["wins"] = team_stats["wins"].fillna(0).astype(int)
    team_stats["losses"] = team_stats["games"] - team_stats["wins"]
    team_stats["win_pct"] = (team_stats["wins"] / team_stats["games"] * 100).where(team_stats["games"] > 0, 0).round(1)

    # Pace = avg possessions * (48 / actual game minutes), where minutes are scoped
    # for garbage/clutch datasets and full-game minutes for all-data datasets.
    avg_possessions = (team_stats["possessions"] + team_stats["opp_possessions"]) / 2
    if {"actual_minutes", "opp_actual_minutes"}.issubset(team_stats.columns):
        team_mins = pd.to_numeric(team_stats["actual_minutes"], errors="coerce")
        opp_mins = pd.to_numeric(team_stats["opp_actual_minutes"], errors="coerce")
        total_game_minutes = (team_mins + opp_mins) / 10.0  # convert summed team-minutes to game-minutes
        pace_from_minutes = avg_possessions * 48 / total_game_minutes.where(total_game_minutes > 0, pd.NA)
        team_stats["pace"] = pace_from_minutes.fillna(0).round(1)
    else:
        team_stats["pace"] = (
            avg_possessions / team_stats["games"].replace(0, pd.NA)
        ).fillna(0).round(1)

    # Strength of Schedule (SOS): average opponent ratings over games played.
    # This is game-weighted (teams faced more often have greater influence).
    if not filtered_df.empty:
        opponent_ratings = team_stats.set_index("team")[["off_rating", "def_rating", "net_rating"]]
        schedule_df = filtered_df[["team", "opponent"]].merge(
            opponent_ratings,
            left_on="opponent",
            right_index=True,
            how="left",
        )

        sos_by_team = schedule_df.groupby("team").agg(
            sos=("net_rating", "mean"),
            opp_avg_off_rating=("off_rating", "mean"),
            opp_avg_def_rating=("def_rating", "mean"),
        ).reset_index()

        team_stats = team_stats.merge(sos_by_team, on="team", how="left")
    else:
        team_stats["sos"] = 0.0
        team_stats["opp_avg_off_rating"] = 0.0
        team_stats["opp_avg_def_rating"] = 0.0

    league_avg_off_rating = float(team_stats["off_rating"].mean()) if len(team_stats) > 0 else 0.0
    league_avg_def_rating = float(team_stats["def_rating"].mean()) if len(team_stats) > 0 else 0.0

    team_stats["sos"] = team_stats["sos"].fillna(0).round(1)
    team_stats["off_sos"] = (team_stats["opp_avg_off_rating"].fillna(0) - league_avg_off_rating).round(1)
    team_stats["def_sos"] = (team_stats["opp_avg_def_rating"].fillna(0) - league_avg_def_rating).round(1)

    # Apply schedule adjustments in the opposite phase:
    # - Opponents with strong offense (high Off SOS) should make your defensive rating look better,
    #   so subtract Off SOS from DRtg.
    # - Opponents with weak/strong defense (Def SOS) should adjust ORtg in the opposite direction,
    #   so subtract Def SOS from ORtg.
    team_stats["adj_net_rating"] = (team_stats["net_rating"] + team_stats["sos"]).round(1)
    team_stats["adj_off_rating"] = (team_stats["off_rating"] - team_stats["def_sos"]).round(1)
    team_stats["adj_def_rating"] = (team_stats["def_rating"] - team_stats["off_sos"]).round(1)

    team_stats = team_stats.drop(columns=["opp_avg_off_rating", "opp_avg_def_rating"], errors="ignore")

    return team_stats


def _safe_percentage(numerator: float, denominator: float) -> float:
    if denominator is None or pd.isna(denominator) or denominator == 0:
        return 0.0
    return float(numerator) / float(denominator) * 100.0


def _safe_average(numerator: float, denominator: float) -> float:
    if denominator is None or pd.isna(denominator) or denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _weighted_mean(series: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    weight_values = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    valid = values.notna() & weight_values.gt(0)
    if not valid.any():
        return 0.0
    return float((values[valid] * weight_values[valid]).sum() / weight_values[valid].sum())


ATTEMPTS_ACCURACY_KINDS = (
    # key, points per make, attempts column(s), makes column(s)
    ("p2", 2, lambda d, p: d[f"{p}fga"] - d[f"{p}fg3a"], lambda d, p: d[f"{p}fgm"] - d[f"{p}fg3m"]),
    ("p3", 3, lambda d, p: d[f"{p}fg3a"], lambda d, p: d[f"{p}fg3m"]),
    ("ft", 1, lambda d, p: d[f"{p}fta"], lambda d, p: d[f"{p}ftm"]),
)


def compute_attempts_accuracy(team_stats: pd.DataFrame) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, float]]:
    """Split each team's net rating into attempts and accuracy on 2s, 3s and free throws.

    ``team_stats`` is the output of ``compute_league_aggregates`` (summed totals per team).
    Per 100 possessions, compared with the league average of the selected games:
      attempts = (attempts - league attempts) x league points per attempt
      accuracy = attempts x (points per attempt - league points per attempt)
    Signs are flipped on defense, so a positive value is always good for the team. The 12
    parts add up to the net rating. Opponents use the same league average and their own
    possessions, as in def_rating.

    Returns ({team: {"points": {...}, "actual": {...}}}, league "actual" values). Values are
    not rounded to 1 decimal, so that the parts add up.
    """
    if team_stats.empty:
        return {}, {}

    def divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        denominator = pd.to_numeric(denominator, errors="coerce").astype(float)
        return (numerator.astype(float) / denominator.where(denominator > 0)).fillna(0.0)

    possessions = {"": _resolve_team_possessions(team_stats), "opp_": _resolve_opp_possessions(team_stats)}
    league_possessions = float(possessions[""].sum())
    points = pd.DataFrame(0.0, index=team_stats.index, columns=["off", "def", "net"])
    actual = pd.DataFrame(0.0, index=team_stats.index, columns=["off", "def", "net"])
    league = {"off": 0.0, "def": 0.0, "net": 0.0}

    for kind, worth, get_attempts, get_makes in ATTEMPTS_ACCURACY_KINDS:
        league_attempts_total = float(get_attempts(team_stats, "").sum())
        league_makes_total = float(get_makes(team_stats, "").sum())
        league_attempts = _safe_average(league_attempts_total * 100.0, league_possessions)
        league_pct = _safe_average(league_makes_total * 100.0, league_attempts_total)
        league_ppa = worth * league_pct / 100.0

        for side, prefix, sign in (("off", "", 1.0), ("def", "opp_", -1.0)):
            attempts = divide(get_attempts(team_stats, prefix) * 100.0, possessions[prefix])
            makes = divide(get_makes(team_stats, prefix) * 100.0, possessions[prefix])
            points[f"{kind}_{side}_att"] = sign * (attempts - league_attempts) * league_ppa
            points[f"{kind}_{side}_acc"] = sign * (worth * makes - attempts * league_ppa)
            points[side] += points[f"{kind}_{side}_att"] + points[f"{kind}_{side}_acc"]
            actual[f"{kind}_{side}_att"] = attempts
            actual[f"{kind}_{side}_acc"] = divide(
                get_makes(team_stats, prefix) * 100.0, get_attempts(team_stats, prefix)
            )
            actual[side] += worth * makes
            league[f"{kind}_{side}_att"] = league_attempts
            league[f"{kind}_{side}_acc"] = league_pct
            league[side] += league_attempts * league_ppa

    points["net"] = points["off"] + points["def"]
    actual["net"] = actual["off"] - actual["def"]

    by_team = {
        team: {
            "points": {key: round(float(value), 6) for key, value in points.loc[index].items()},
            "actual": {key: round(float(value), 6) for key, value in actual.loc[index].items()},
        }
        for index, team in team_stats["team"].items()
    }
    return by_team, {key: round(float(value), 6) for key, value in league.items()}


def compute_league_summary_averages(
    df: pd.DataFrame,
    team_stats_df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
    scope_metrics_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute league-wide summary values using aggregate totals where possible."""
    filtered_df = _apply_league_filters(
        df=df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )
    if filtered_df.empty or team_stats_df.empty:
        return {}

    team_count = max(int(len(team_stats_df)), 1)
    total_team_games = float(len(filtered_df))
    total_wins = float((filtered_df["pts"] > filtered_df["opp_pts"]).sum())

    totals = {
        col: float(pd.to_numeric(filtered_df[col], errors="coerce").fillna(0.0).sum())
        for col in [
            "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "pts",
            "opp_fgm", "opp_fga", "opp_fg3m", "opp_fg3a", "opp_ftm", "opp_fta",
            "opp_oreb", "opp_dreb", "opp_tov", "opp_pts",
        ]
        if col in filtered_df.columns
    }

    poss = pd.to_numeric(_resolve_team_possessions(filtered_df), errors="coerce").fillna(0.0)
    opp_poss = pd.to_numeric(_resolve_opp_possessions(filtered_df), errors="coerce").fillna(0.0)
    total_poss = float(poss.sum())
    total_opp_poss = float(opp_poss.sum())

    league_averages = {
        "games": round(total_team_games / team_count, 1),
        "wins": round(total_wins / team_count, 1),
        "losses": round((total_team_games - total_wins) / team_count, 1),
        "win_pct": round(_safe_average(total_wins, total_team_games) * 100, 1),
        "ppg": round(_safe_average(totals.get("pts", 0.0), total_team_games), 1),
        "opp_ppg": round(_safe_average(totals.get("opp_pts", 0.0), total_team_games), 1),
        "fg_pct": round(_safe_percentage(totals.get("fgm", 0.0), totals.get("fga", 0.0)), 1),
        "fg3_pct": round(_safe_percentage(totals.get("fg3m", 0.0), totals.get("fg3a", 0.0)), 1),
        "ft_pct": round(_safe_percentage(totals.get("ftm", 0.0), totals.get("fta", 0.0)), 1),
        "fg2_pct": round(_safe_percentage(
            totals.get("fgm", 0.0) - totals.get("fg3m", 0.0),
            totals.get("fga", 0.0) - totals.get("fg3a", 0.0),
        ), 1),
        "fg3a_rate": round(_safe_percentage(totals.get("fg3a", 0.0), totals.get("fga", 0.0)), 1),
        "efg_pct": round(_safe_percentage(
            totals.get("fgm", 0.0) + 0.5 * totals.get("fg3m", 0.0),
            totals.get("fga", 0.0),
        ), 1),
        "oreb_pct": round(_safe_percentage(
            totals.get("oreb", 0.0),
            totals.get("oreb", 0.0) + totals.get("opp_dreb", 0.0),
        ), 1),
        "dreb_pct": round(_safe_percentage(
            totals.get("dreb", 0.0),
            totals.get("dreb", 0.0) + totals.get("opp_oreb", 0.0),
        ), 1),
        "tov_pct": round(_safe_percentage(totals.get("tov", 0.0), total_poss), 1),
        "ball_handling": round(100.0 - _safe_percentage(totals.get("tov", 0.0), total_poss), 1),
        "ft_rate": round(_safe_percentage(totals.get("ftm", 0.0), totals.get("fga", 0.0)), 1),
        "off_rating": round(_safe_percentage(totals.get("pts", 0.0), total_poss), 1),
        "def_rating": round(_safe_percentage(totals.get("opp_pts", 0.0), total_opp_poss), 1),
        "opp_efg_pct": round(_safe_percentage(
            totals.get("opp_fgm", 0.0) + 0.5 * totals.get("opp_fg3m", 0.0),
            totals.get("opp_fga", 0.0),
        ), 1),
        "opp_ft_pct": round(_safe_percentage(totals.get("opp_ftm", 0.0), totals.get("opp_fta", 0.0)), 1),
        "opp_fg2_pct": round(_safe_percentage(
            totals.get("opp_fgm", 0.0) - totals.get("opp_fg3m", 0.0),
            totals.get("opp_fga", 0.0) - totals.get("opp_fg3a", 0.0),
        ), 1),
        "opp_fg3_pct": round(_safe_percentage(totals.get("opp_fg3m", 0.0), totals.get("opp_fg3a", 0.0)), 1),
        "opp_fg3a_rate": round(_safe_percentage(totals.get("opp_fg3a", 0.0), totals.get("opp_fga", 0.0)), 1),
        "opp_tov_pct": round(_safe_percentage(totals.get("opp_tov", 0.0), total_opp_poss), 1),
        "opp_ball_handling": round(100.0 - _safe_percentage(totals.get("opp_tov", 0.0), total_opp_poss), 1),
        "opp_oreb_pct": round(_safe_percentage(
            totals.get("opp_oreb", 0.0),
            totals.get("opp_oreb", 0.0) + totals.get("dreb", 0.0),
        ), 1),
        "opp_ft_rate": round(_safe_percentage(totals.get("opp_ftm", 0.0), totals.get("opp_fga", 0.0)), 1),
    }
    league_averages["net_rating"] = round(
        _safe_percentage(totals.get("pts", 0.0), total_poss)
        - _safe_percentage(totals.get("opp_pts", 0.0), total_opp_poss),
        1,
    )

    if {"actual_minutes", "opp_actual_minutes"}.issubset(filtered_df.columns):
        team_minutes = float(pd.to_numeric(filtered_df["actual_minutes"], errors="coerce").fillna(0.0).sum())
        opp_minutes = float(pd.to_numeric(filtered_df["opp_actual_minutes"], errors="coerce").fillna(0.0).sum())
        total_game_minutes = (team_minutes + opp_minutes) / 10.0
        avg_possessions = (total_poss + total_opp_poss) / 2.0
        league_averages["pace"] = round(_safe_average(avg_possessions * 48.0, total_game_minutes), 1)
    else:
        avg_possessions = (total_poss + total_opp_poss) / 2.0
        league_averages["pace"] = round(_safe_average(avg_possessions, total_team_games), 1)

    game_weights = pd.to_numeric(team_stats_df.get("games"), errors="coerce").fillna(0.0)
    league_averages["sos"] = round(_weighted_mean(team_stats_df.get("sos"), game_weights), 1)
    league_averages["off_sos"] = round(_weighted_mean(team_stats_df.get("off_sos"), game_weights), 1)
    league_averages["def_sos"] = round(_weighted_mean(team_stats_df.get("def_sos"), game_weights), 1)
    league_averages["adj_net_rating"] = round(league_averages["net_rating"] + league_averages["sos"], 1)
    league_averages["adj_off_rating"] = round(league_averages["off_rating"] - league_averages["def_sos"], 1)
    league_averages["adj_def_rating"] = round(league_averages["def_rating"] - league_averages["off_sos"], 1)

    if scope_metrics_df is not None and not scope_metrics_df.empty:
        scope_games = pd.to_numeric(scope_metrics_df.get("scope_games"), errors="coerce").fillna(0.0)
        league_averages["scope_games"] = round(float(scope_games.sum()) / team_count, 1)
        all_minutes = pd.to_numeric(scope_metrics_df.get("all_minutes"), errors="coerce").fillna(0.0)
        segment_minutes = pd.to_numeric(scope_metrics_df.get("segment_minutes"), errors="coerce").fillna(0.0)
        if all_minutes.sum() > 0:
            league_averages["scope_time_pct"] = round(float(segment_minutes.sum() / all_minutes.sum() * 100.0), 1)
        else:
            league_averages["scope_time_pct"] = 0.0

    return league_averages


def _apply_league_filters(
    df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
) -> pd.DataFrame:
    filtered_df = df.copy()

    if start_date:
        filtered_df = filtered_df[filtered_df["game_date"] >= pd.to_datetime(start_date)]
    if end_date:
        filtered_df = filtered_df[filtered_df["game_date"] <= pd.to_datetime(end_date)]
    # NBA Cup final never counts in league stats (always excluded)
    filtered_df = filtered_df[filtered_df["game_type"] != "nba_cup_final"]

    if exclude_playoffs:
        # Exclude playoffs and play-in games
        # Note: nba_cup_semi IS included as it counts toward regular season stats
        filtered_df = filtered_df[~filtered_df["game_type"].isin(["playoffs", "play_in"])]

    # Last N games is applied per team (different teams can span different date windows)
    if last_n_games is not None and last_n_games > 0:
        filtered_df = (
            filtered_df.sort_values("game_date")
            .groupby("team", group_keys=False)
            .tail(last_n_games)
        )
    return filtered_df

def compute_scope_time_metrics(
    all_df: pd.DataFrame,
    scoped_df: pd.DataFrame,
    data_scope: str,
    start_date: Optional[str],
    end_date: Optional[str],
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
) -> pd.DataFrame:
    """Compute per-team scope coverage metrics for League Summary scoped views.

    Returns columns:
      - team
      - scope_games: number of games that contain the scoped segment
      - scope_time_pct: percent of total game time in the scoped segment
    """
    if str(data_scope or "all").strip().lower() == "all":
        return pd.DataFrame(columns=["team", "scope_games", "scope_time_pct"])

    base = _apply_league_filters(
        df=all_df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )
    scoped = _apply_league_filters(
        df=scoped_df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )
    if base.empty:
        return pd.DataFrame(columns=["team", "scope_games", "scope_time_pct"])

    base_work = base[["team", "game_id", "actual_minutes"]].copy()
    scoped_work = scoped[["team", "game_id", "actual_minutes"]].copy() if not scoped.empty else pd.DataFrame(
        columns=["team", "game_id", "actual_minutes"]
    )

    for frame in (base_work, scoped_work):
        frame["game_id"] = (
            frame["game_id"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(10)
        )
        frame["actual_minutes"] = pd.to_numeric(frame["actual_minutes"], errors="coerce").fillna(0.0)

    merged = base_work.merge(
        scoped_work.rename(columns={"actual_minutes": "scope_minutes"}),
        on=["team", "game_id"],
        how="left",
    )
    merged["scope_minutes"] = pd.to_numeric(merged["scope_minutes"], errors="coerce").fillna(0.0)
    merged["all_minutes"] = pd.to_numeric(merged["actual_minutes"], errors="coerce").fillna(0.0)

    merged["segment_minutes"] = merged["scope_minutes"].clip(lower=0.0)

    summary = merged.groupby("team", as_index=False).agg(
        scope_games=("segment_minutes", lambda s: int((pd.to_numeric(s, errors="coerce").fillna(0.0) > 0).sum())),
        all_minutes=("all_minutes", "sum"),
        segment_minutes=("segment_minutes", "sum"),
    )
    summary["scope_time_pct"] = (
        summary["segment_minutes"] / summary["all_minutes"].replace(0, pd.NA) * 100
    ).fillna(0.0).round(1)

    return summary[["team", "scope_games", "scope_time_pct", "all_minutes", "segment_minutes"]]

def _compute_stat_value(df: pd.DataFrame, stat: str) -> pd.Series:
    """Compute a stat value for each row in the dataframe."""
    poss = _resolve_team_possessions(df)
    opp_poss = _resolve_opp_possessions(df)

    if stat == "pts":
        return df["pts"]
    elif stat == "fg_pct":
        return (df["fgm"] / df["fga"] * 100).round(1)
    elif stat == "fg3_pct":
        return (df["fg3m"] / df["fg3a"] * 100).round(1)
    elif stat == "ft_pct":
        return (df["ftm"] / df["fta"] * 100).round(1)
    elif stat == "efg_pct":
        return ((df["fgm"] + 0.5 * df["fg3m"]) / df["fga"] * 100).round(1)
    elif stat == "oreb":
        return df["oreb"]
    elif stat == "dreb":
        return df["dreb"]
    elif stat == "reb":
        return df["oreb"] + df["dreb"]
    elif stat == "tov":
        return df["tov"]
    elif stat == "tov_pct":
        return (df["tov"] / poss.replace(0, pd.NA) * 100).fillna(0).round(1)
    elif stat == "off_rating":
        return (df["pts"] / poss.replace(0, pd.NA) * 100).fillna(0).round(1)
    elif stat == "def_rating":
        return (df["opp_pts"] / opp_poss.replace(0, pd.NA) * 100).fillna(0).round(1)
    elif stat == "net_rating":
        off_rtg = df["pts"] / poss.replace(0, pd.NA) * 100
        def_rtg = df["opp_pts"] / opp_poss.replace(0, pd.NA) * 100
        return (off_rtg - def_rtg).fillna(0).round(1)
    elif stat == "ball_handling":
        tov_pct = df["tov"] / poss.replace(0, pd.NA) * 100
        return (100 - tov_pct).fillna(100).round(1)
    elif stat == "oreb_pct":
        return (df["oreb"] / (df["oreb"] + df["opp_dreb"]) * 100).round(1)
    elif stat == "ft_rate":
        return (df["ftm"] / df["fga"] * 100).round(1)
    elif stat == "opp_efg_pct":
        return ((df["opp_fgm"] + 0.5 * df["opp_fg3m"]) / df["opp_fga"] * 100).round(1)
    elif stat == "opp_ft_pct":
        return (df["opp_ftm"] / df["opp_fta"] * 100).round(1)
    elif stat == "opp_ball_handling":
        opp_tov_pct = df["opp_tov"] / opp_poss.replace(0, pd.NA) * 100
        return (100 - opp_tov_pct).fillna(100).round(1)
    elif stat == "opp_oreb_pct":
        return (df["opp_oreb"] / (df["opp_oreb"] + df["dreb"]) * 100).round(1)
    elif stat == "opp_ft_rate":
        return (df["opp_ftm"] / df["opp_fga"] * 100).round(1)
    elif stat == "fg2_pct":
        fg2m = df["fgm"] - df["fg3m"]
        fg2a = df["fga"] - df["fg3a"]
        return (fg2m / fg2a * 100).round(1)
    elif stat == "fg3a_rate":
        return (df["fg3a"] / df["fga"] * 100).round(1)
    elif stat == "opp_fg2_pct":
        opp_fg2m = df["opp_fgm"] - df["opp_fg3m"]
        opp_fg2a = df["opp_fga"] - df["opp_fg3a"]
        return (opp_fg2m / opp_fg2a * 100).round(1)
    elif stat == "opp_fg3_pct":
        return (df["opp_fg3m"] / df["opp_fg3a"] * 100).round(1)
    elif stat == "opp_fg3a_rate":
        return (df["opp_fg3a"] / df["opp_fga"] * 100).round(1)
    elif stat == "pace":
        avg_poss = (poss + opp_poss) / 2
        if {"actual_minutes", "opp_actual_minutes"}.issubset(df.columns):
            team_mins = pd.to_numeric(df["actual_minutes"], errors="coerce")
            opp_mins = pd.to_numeric(df["opp_actual_minutes"], errors="coerce")
            game_mins = (team_mins + opp_mins) / 10.0  # team-minutes -> game-minutes
            return (avg_poss * 48 / game_mins.where(game_mins > 0, pd.NA)).fillna(0).round(1)
        return avg_poss.fillna(0).round(1)
    else:
        return pd.Series([0] * len(df), index=df.index)


def compute_league_average(df: pd.DataFrame, stat: str) -> float:
    """Compute the league-wide average for a stat across all games."""
    df_copy = df.copy()
    values = _compute_stat_value(df_copy, stat)
    return round(values.mean(), 1) if len(values) > 0 else 0.0


def compute_trend_series(df: pd.DataFrame, team: str, stat: str, exclude_non_regular: bool = False) -> pd.DataFrame:
    team_df = df[df["team"] == team].copy()

    # NBA Cup final never counts in stats (always excluded)
    team_df = team_df[team_df["game_type"] != "nba_cup_final"]

    # Filter out non-regular-season games if requested
    if exclude_non_regular:
        # Exclude playoffs and play-in games
        # Note: nba_cup_semi IS included as it counts toward regular season stats
        team_df = team_df[~team_df["game_type"].isin(["playoffs", "play_in"])]

    team_df = team_df.sort_values("game_date")

    team_df["value"] = _compute_stat_value(team_df, stat)

    # Determine win/loss from points if wl is missing
    team_df["wl"] = team_df.apply(
        lambda row: row["wl"] if pd.notna(row["wl"]) and row["wl"] in ["W", "L"]
        else ("W" if row["pts"] > row["opp_pts"] else "L"),
        axis=1
    )

    team_df["ma_5"] = team_df["value"].rolling(window=5, min_periods=1).mean().round(1)
    team_df["ma_10"] = team_df["value"].rolling(window=10, min_periods=1).mean().round(1)

    result = team_df[["game_id", "game_date", "opponent", "home_away", "value", "ma_5", "ma_10", "wl"]].copy()
    result["game_date"] = result["game_date"].dt.strftime("%Y-%m-%d")

    return result


# Factor labels for Contribution Analysis
CONTRIBUTION_FACTOR_LABELS = {
    "shooting": "Shooting (eFG%)",
    "ball_handling": "Ball Handling",
    "orebounding": "Offensive Rebounding",
    "free_throws": "Free Throws",
    "opp_shooting": "Opp Shooting (eFG%)",
    "opp_ball_handling": "Opp Ball Handling",
    "opp_orebounding": "Opp Off Rebounding",
    "opp_free_throws": "Opp Free Throws",
}

# Map contribution factor keys to stat keys for trend computation
CONTRIBUTION_FACTOR_TO_STAT = {
    "shooting": "efg_pct",
    "ball_handling": "ball_handling",
    "orebounding": "oreb_pct",
    "free_throws": "ft_rate",
    "opp_shooting": "opp_efg_pct",
    "opp_ball_handling": "opp_ball_handling",
    "opp_orebounding": "opp_oreb_pct",
    "opp_free_throws": "opp_ft_rate",
}


def _normalize_contrib_game_id(game_id: Any) -> str:
    """Normalize game IDs to 10-digit strings for joins with contribution JSON."""
    if pd.isna(game_id):
        return ""
    gid = str(game_id).strip()
    if gid.endswith(".0"):
        gid = gid[:-2]
    digits = "".join(ch for ch in gid if ch.isdigit())
    if not digits:
        return gid
    return digits.zfill(10)


def _compute_factor_trend_from_snapshots(factor_snapshots: list, factor_key: str) -> list:
    """Build mini-chart trend series from per-game factor values.

    A game with no chances for this factor (for example, no rebound chance in
    clutch time) has the value None. The 5-game average skips it.
    """
    ordered = sorted(factor_snapshots, key=lambda s: s["game_date"])
    running_values = []
    trend_data = []

    for snap in ordered:
        value = snap["factor_values"].get(factor_key)
        if value is not None:
            running_values.append(value)
        recent = running_values[-5:]

        trend_data.append({
            "game_id": snap["game_id"],
            "game_date": snap["game_date"].strftime("%Y-%m-%d") if pd.notna(snap["game_date"]) else "",
            "opponent": snap["opponent"],
            "home_away": snap["home_away"],
            "value": round(value, 1) if value is not None else None,
            "ma_5": round(sum(recent) / len(recent), 1) if recent else None,
            "wl": snap["wl"],
        })

    return trend_data


CONTRIBUTION_BASE_FACTORS = ["shooting", "ball_handling", "orebounding", "free_throws"]
CONTRIBUTION_ALL_FACTORS = CONTRIBUTION_BASE_FACTORS + [f"opp_{f}" for f in CONTRIBUTION_BASE_FACTORS]


_FACTOR_TOTAL_COLUMNS = ["fgm", "fga", "fg3m", "ftm", "oreb", "dreb", "tov"]


def _factor_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Return the columns needed for the 8 factors, with possessions, as numbers."""
    columns = _FACTOR_TOTAL_COLUMNS + [f"opp_{col}" for col in _FACTOR_TOTAL_COLUMNS]
    totals = df[columns].apply(pd.to_numeric, errors="coerce")
    # Estimate possessions only when they are missing. In clutch time, 0 is a real value.
    for column, actual_column, estimate in (
        ("poss", "actual_poss", _estimated_team_possessions),
        ("opp_poss", "opp_actual_poss", _estimated_opp_possessions),
    ):
        if actual_column in df.columns:
            totals[column] = pd.to_numeric(df[actual_column], errors="coerce").fillna(estimate(df))
        else:
            totals[column] = estimate(df)
    return totals.fillna(0.0)


def _factor_values_from_totals(totals: Any) -> Dict[str, float]:
    """Compute the 8 factors (0-100 scale) from summed totals, as League Summary does.

    A factor with no chances (for example, no shots or no rebounds) is left out,
    because 0 out of 0 is not 0%.
    """
    values: Dict[str, float] = {}
    for prefix, other in (("", "opp_"), ("opp_", "")):
        fga = totals[f"{prefix}fga"]
        poss = totals[f"{prefix}poss"]
        rebound_chances = totals[f"{prefix}oreb"] + totals[f"{other}dreb"]
        if fga > 0:
            made = totals[f"{prefix}fgm"] + 0.5 * totals[f"{prefix}fg3m"]
            values[f"{prefix}shooting"] = float(made / fga * 100)
            values[f"{prefix}free_throws"] = float(totals[f"{prefix}ftm"] / fga * 100)
        if poss > 0:
            values[f"{prefix}ball_handling"] = float(100 - totals[f"{prefix}tov"] / poss * 100)
        if rebound_chances > 0:
            values[f"{prefix}orebounding"] = float(totals[f"{prefix}oreb"] / rebound_chances * 100)
    return values


def _compute_contribution_baselines(league_window_df: pd.DataFrame) -> Dict[str, float]:
    """League average of each factor (0-100 scale) over the games being analyzed.

    A factor and its opponent version must share one baseline. Then the baseline
    cancels in team minus opponent, and it cannot change the predicted net rating.
    With "last N games" the two sides can differ slightly (the games are not the
    same for both teams), so use the midpoint.
    """
    avgs = _factor_values_from_totals(_factor_totals(league_window_df).sum())
    baselines: Dict[str, float] = {}
    for factor in CONTRIBUTION_BASE_FACTORS:
        opp_factor = f"opp_{factor}"
        if factor in avgs and opp_factor in avgs:
            baselines[factor] = baselines[opp_factor] = (avgs[factor] + avgs[opp_factor]) / 2
    return baselines


def _average_model_coefficients(
    league_window_df: pd.DataFrame,
    contributions_data: Dict[str, Any],
) -> Optional[Dict[str, float]]:
    """Average the stored model coefficients over the games being analyzed.

    Each game has the coefficients of the multi-season model trained up to its
    date. Some games have no record (for example, a clutch game in which only one
    team had a possession), so use one set of coefficients for the whole period.
    """
    window_ids = set(league_window_df["game_id"].map(_normalize_contrib_game_id))
    contrib_games = contributions_data.get("games", []) if isinstance(contributions_data, dict) else []

    game_coefficients = []
    for game in contrib_games:
        if not isinstance(game, dict) or _normalize_contrib_game_id(game.get("game_id")) not in window_ids:
            continue
        model_info = game.get("model")
        coefficients = model_info.get("coefficients") if isinstance(model_info, dict) else None
        if not isinstance(coefficients, dict):
            continue
        if all(coefficients.get(factor) is not None for factor in CONTRIBUTION_BASE_FACTORS):
            game_coefficients.append(coefficients)

    if not game_coefficients:
        return None
    return {
        factor: sum(float(coefs[factor]) for coefs in game_coefficients) / len(game_coefficients)
        for factor in CONTRIBUTION_BASE_FACTORS
    }


def _compute_factor_contributions(
    values: Dict[str, float],
    coefficients: Dict[str, float],
    baselines: Dict[str, float],
) -> Dict[str, float]:
    """Contribution = coefficient x (team value - league average); opponent factors are negated.

    The stored per-game contributions are not used. They are measured from the
    average of the multi-season training window, and averaging them gives a game
    with 3 clutch possessions the same weight as a game with 20.
    """
    contributions: Dict[str, float] = {}
    for factor in CONTRIBUTION_ALL_FACTORS:
        if factor not in values or factor not in baselines:
            contributions[factor] = 0.0
            continue
        sign = -1 if factor.startswith("opp_") else 1
        # Coefficients are per 1.0 (0-1 scale); values and baselines are percentages.
        coef = coefficients[factor.removeprefix("opp_")] / 100
        contributions[factor] = sign * coef * (values[factor] - baselines[factor])
    return contributions


def compute_contribution_analysis(
    team_df: pd.DataFrame,
    league_df: pd.DataFrame,
    contributions_data: Dict[str, Any],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute contribution analysis for one team over a period.

    The team's 8 factor values come from its totals over the period, and are
    compared with the league average over the same period (same dates, or each
    team's last N games). Both are the same as in League Summary. Only the model
    coefficients come from the contribution JSON.
    """
    league_window_df = _apply_league_filters(
        df=league_df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )
    baselines = _compute_contribution_baselines(league_window_df)
    coefficients = _average_model_coefficients(league_window_df, contributions_data)

    filtered_team = team_df.copy()

    # NBA Cup final is always excluded.
    filtered_team = filtered_team[filtered_team["game_type"] != "nba_cup_final"]

    if exclude_playoffs:
        filtered_team = filtered_team[~filtered_team["game_type"].isin(["playoffs", "play_in"])]

    if start_date:
        filtered_team = filtered_team[filtered_team["game_date"] >= pd.to_datetime(start_date)]
    if end_date:
        filtered_team = filtered_team[filtered_team["game_date"] <= pd.to_datetime(end_date)]

    filtered_team = filtered_team.sort_values("game_date")

    if last_n_games is not None and last_n_games > 0:
        filtered_team = filtered_team.tail(last_n_games)

    if filtered_team.empty:
        raise ValueError("No games found for the specified team and date range")

    if coefficients is None:
        raise ValueError("No contribution records found for the specified date range")

    factor_snapshots = []
    filtered_team = filtered_team.reset_index(drop=True)
    game_totals = _factor_totals(filtered_team)

    for index, row in filtered_team.iterrows():
        wl_value = row.get("wl")
        if pd.isna(wl_value) or wl_value not in ["W", "L"]:
            wl_value = "W" if float(row.get("pts", 0) or 0) > float(row.get("opp_pts", 0) or 0) else "L"

        factor_snapshots.append({
            "game_id": _normalize_contrib_game_id(row.get("game_id")),
            "game_date": pd.to_datetime(row.get("game_date"), errors="coerce"),
            "opponent": str(row.get("opponent", "")),
            "home_away": str(row.get("home_away", "home") or "home"),
            "wl": str(wl_value),
            "factor_values": _factor_values_from_totals(game_totals.loc[index]),
        })

    games_analyzed = len(filtered_team)
    wins = int((filtered_team["pts"] > filtered_team["opp_pts"]).sum())
    losses = games_analyzed - wins
    win_pct = round(wins / games_analyzed, 3) if games_analyzed > 0 else 0.0

    team_stats = _compute_team_period_stats(filtered_team)
    actual_net_rating = team_stats.get("net_rating", 0.0)

    team_values = _factor_values_from_totals(game_totals.sum())
    contributions = {
        factor: round(value, 2)
        for factor, value in _compute_factor_contributions(
            team_values, coefficients, baselines
        ).items()
    }
    factor_values = {factor: round(value, 2) for factor, value in team_values.items()}
    league_avgs_out = {factor: round(value, 2) for factor, value in baselines.items()}

    predicted_net_rating = round(sum(contributions.values()), 1)

    sorted_factors = sorted(
        ((factor, value) for factor, value in contributions.items() if factor in factor_values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    top_4 = sorted_factors[:4]

    top_contributors = []
    for factor_key, contribution_val in top_4:
        trend_data = _compute_factor_trend_from_snapshots(factor_snapshots, factor_key)
        top_contributors.append({
            "factor": factor_key,
            "factor_label": CONTRIBUTION_FACTOR_LABELS.get(factor_key, factor_key),
            "value": factor_values.get(factor_key, 0),
            "league_avg": league_avgs_out.get(factor_key, 0),
            "contribution": contribution_val,
            "trend_data": trend_data,
        })

    first_date = filtered_team["game_date"].min()
    last_date = filtered_team["game_date"].max()

    return {
        "games_analyzed": games_analyzed,
        "league_games": int(league_window_df["game_id"].nunique()),
        "wins": wins,
        "losses": losses,
        "win_pct": win_pct,
        "net_rating": round(actual_net_rating, 1),
        "predicted_net_rating": predicted_net_rating,
        "contributions": contributions,
        "factor_values": factor_values,
        "league_averages": league_avgs_out,
        "top_contributors": top_contributors,
        "intercept": 0.0,
        "start_date": first_date.strftime("%Y-%m-%d") if pd.notna(first_date) else "",
        "end_date": last_date.strftime("%Y-%m-%d") if pd.notna(last_date) else "",
    }


def _compute_team_period_stats(team_df: pd.DataFrame) -> Dict[str, float]:
    """Compute aggregated stats for a team over a period."""
    if team_df.empty:
        return {}

    # Sum up counting stats
    totals = {
        "fgm": team_df["fgm"].sum(),
        "fga": team_df["fga"].sum(),
        "fg3m": team_df["fg3m"].sum(),
        "fg3a": team_df["fg3a"].sum(),
        "ftm": team_df["ftm"].sum(),
        "fta": team_df["fta"].sum(),
        "oreb": team_df["oreb"].sum(),
        "dreb": team_df["dreb"].sum(),
        "tov": team_df["tov"].sum(),
        "pts": team_df["pts"].sum(),
        "opp_fgm": team_df["opp_fgm"].sum(),
        "opp_fga": team_df["opp_fga"].sum(),
        "opp_fg3m": team_df["opp_fg3m"].sum(),
        "opp_ftm": team_df["opp_ftm"].sum(),
        "opp_fta": team_df["opp_fta"].sum(),
        "opp_oreb": team_df["opp_oreb"].sum(),
        "opp_dreb": team_df["opp_dreb"].sum(),
        "opp_tov": team_df["opp_tov"].sum(),
        "opp_pts": team_df["opp_pts"].sum(),
    }

    # Compute rate stats
    stats = {}

    # eFG%
    if totals["fga"] > 0:
        stats["efg_pct"] = (totals["fgm"] + 0.5 * totals["fg3m"]) / totals["fga"] * 100
    else:
        stats["efg_pct"] = 0

    # Ball Handling (100 - TOV%), using actual possessions
    poss = (
        pd.to_numeric(team_df["actual_poss"], errors="coerce").where(
            pd.to_numeric(team_df["actual_poss"], errors="coerce") > 0
        ).sum()
        if "actual_poss" in team_df.columns else 0
    )
    if poss <= 0:
        poss = totals["fga"] + 0.32 * totals["fta"] - totals["oreb"] + totals["tov"]
    if poss > 0:
        tov_pct = totals["tov"] / poss * 100
        stats["ball_handling"] = 100 - tov_pct
    else:
        stats["ball_handling"] = 100

    # OREB%
    oreb_denom = totals["oreb"] + totals["opp_dreb"]
    if oreb_denom > 0:
        stats["oreb_pct"] = totals["oreb"] / oreb_denom * 100
    else:
        stats["oreb_pct"] = 0

    # FT Rate
    if totals["fga"] > 0:
        stats["ft_rate"] = totals["ftm"] / totals["fga"] * 100
    else:
        stats["ft_rate"] = 0

    # Opponent stats
    if totals["opp_fga"] > 0:
        stats["opp_efg_pct"] = (totals["opp_fgm"] + 0.5 * totals["opp_fg3m"]) / totals["opp_fga"] * 100
    else:
        stats["opp_efg_pct"] = 0

    opp_poss = (
        pd.to_numeric(team_df["opp_actual_poss"], errors="coerce").where(
            pd.to_numeric(team_df["opp_actual_poss"], errors="coerce") > 0
        ).sum()
        if "opp_actual_poss" in team_df.columns else 0
    )
    if opp_poss <= 0:
        opp_poss = totals["opp_fga"] + 0.32 * totals["opp_fta"] - totals["opp_oreb"] + totals["opp_tov"]
    if opp_poss > 0:
        opp_tov_pct = totals["opp_tov"] / opp_poss * 100
        stats["opp_ball_handling"] = 100 - opp_tov_pct
    else:
        stats["opp_ball_handling"] = 100

    opp_oreb_denom = totals["opp_oreb"] + totals["dreb"]
    if opp_oreb_denom > 0:
        stats["opp_oreb_pct"] = totals["opp_oreb"] / opp_oreb_denom * 100
    else:
        stats["opp_oreb_pct"] = 0

    if totals["opp_fga"] > 0:
        stats["opp_ft_rate"] = totals["opp_ftm"] / totals["opp_fga"] * 100
    else:
        stats["opp_ft_rate"] = 0

    # Ratings using actual possessions
    stats["off_rating"] = totals["pts"] / poss * 100 if poss > 0 else 0
    stats["def_rating"] = totals["opp_pts"] / opp_poss * 100 if opp_poss > 0 else 0
    # Not rounded before subtracting, the same as compute_league_aggregates
    stats["net_rating"] = stats["off_rating"] - stats["def_rating"]

    return {k: round(v, 1) for k, v in stats.items()}


def _compute_factor_trend(team_df: pd.DataFrame, stat: str) -> list:
    """Compute trend data for a specific factor/stat."""
    sorted_df = team_df.sort_values("game_date").copy()

    sorted_df["value"] = _compute_stat_value(sorted_df, stat)
    sorted_df["ma_5"] = sorted_df["value"].rolling(window=5, min_periods=1).mean().round(1)

    # Determine win/loss
    sorted_df["wl"] = sorted_df.apply(
        lambda row: row["wl"] if pd.notna(row.get("wl")) and row.get("wl") in ["W", "L"]
        else ("W" if row["pts"] > row["opp_pts"] else "L"),
        axis=1
    )

    result = []
    for _, row in sorted_df.iterrows():
        result.append({
            "game_id": str(row["game_id"]),
            "game_date": row["game_date"].strftime("%Y-%m-%d") if pd.notna(row["game_date"]) else "",
            "opponent": str(row.get("opponent", "")),
            "home_away": str(row.get("home_away", "")),
            "value": round(float(row["value"]) if pd.notna(row["value"]) else 0, 1),
            "ma_5": round(float(row["ma_5"]) if pd.notna(row["ma_5"]) else 0, 1),
            "wl": str(row["wl"]),
        })

    return result


def compute_league_top_contributors(
    league_df: pd.DataFrame,
    contributions_data: Dict[str, Any],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    exclude_playoffs: bool = False,
    last_n_games: Optional[int] = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute league-wide top contributors, with the same method as compute_contribution_analysis()."""
    filtered_df = _apply_league_filters(
        df=league_df,
        start_date=start_date,
        end_date=end_date,
        exclude_playoffs=exclude_playoffs,
        last_n_games=last_n_games,
    )

    if filtered_df.empty:
        return {
            "top_positive": [],
            "top_negative": [],
            "league_averages": {},
            "coefficients": {},
            "start_date": start_date or "",
            "end_date": end_date or "",
        }

    baselines = _compute_contribution_baselines(filtered_df)
    coefficients = _average_model_coefficients(filtered_df, contributions_data)

    if coefficients is None:
        return {
            "top_positive": [],
            "top_negative": [],
            "league_averages": {},
            "coefficients": {},
            "start_date": "",
            "end_date": "",
        }

    all_contributions = []

    for team, team_games in filtered_df.groupby("team"):
        team_values = _factor_values_from_totals(_factor_totals(team_games).sum())
        team_contributions = _compute_factor_contributions(team_values, coefficients, baselines)

        for factor, value in team_values.items():
            all_contributions.append({
                "team": str(team),
                "factor": factor,
                "factor_label": CONTRIBUTION_FACTOR_LABELS.get(factor, factor),
                "value": round(value, 1),
                "contribution": round(team_contributions[factor], 2),
            })

    # Sort by contribution
    sorted_positive = sorted(
        [c for c in all_contributions if c["contribution"] > 0],
        key=lambda x: x["contribution"],
        reverse=True
    )[:top_n]

    sorted_negative = sorted(
        [c for c in all_contributions if c["contribution"] < 0],
        key=lambda x: x["contribution"]
    )[:top_n]

    league_avgs_out = {factor: round(value, 2) for factor, value in baselines.items()}
    coefficients_out = {
        factor: round(coefficients[factor.removeprefix("opp_")], 4)
        for factor in CONTRIBUTION_ALL_FACTORS
    }

    first_date = filtered_df["game_date"].min()
    last_date = filtered_df["game_date"].max()

    return {
        "league_games": int(filtered_df["game_id"].nunique()),
        "top_positive": sorted_positive,
        "top_negative": sorted_negative,
        "league_averages": league_avgs_out,
        "coefficients": coefficients_out,
        "start_date": first_date.strftime("%Y-%m-%d") if pd.notna(first_date) else "",
        "end_date": last_date.strftime("%Y-%m-%d") if pd.notna(last_date) else "",
    }
