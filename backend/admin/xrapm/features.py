from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


COUNTING_STATS = ["points", "fga", "fta", "fg3a", "ast", "tov", "orb", "drb", "stl", "blk", "pf"]
EXTRA_AGG_STATS = ["fgm", "fg3m"]
FEATURE_COLUMNS = [
    "age",
    "height_inches",
    "weight_lbs",
    "bmi",
    "minutes",
    "games_played",
    "starter_rate",
    "usage_proxy",
    "points_per_100",
    "fga_per_100",
    "fta_per_100",
    "fg3a_per_100",
    "ast_per_100",
    "tov_per_100",
    "orb_per_100",
    "drb_per_100",
    "stl_per_100",
    "blk_per_100",
    "pf_per_100",
    "ts_pct",
    "efg_pct",
    "three_point_rate",
    "free_throw_rate",
    "assist_rate_approx",
    "turnover_rate_approx",
    "orb_pct_approx",
    "drb_pct_approx",
    "stl_rate_approx",
    "blk_rate_approx",
    "small_guard",
    "big_guard",
    "wing",
    "forward",
    "center",
    "high_usage_creator",
    "low_usage_spacer",
    "rim_protector",
    "rebound_big",
    "defensive_activity_guard",
    "low_usage_defender",
]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.replace(0, np.nan)
    return (num / den).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _age_years(birthdate: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    birth = pd.to_datetime(birthdate, errors="coerce", format="mixed")
    return ((as_of - birth).dt.days / 365.25).fillna(0.0)


def add_archetypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    height = pd.to_numeric(out.get("height_inches"), errors="coerce").fillna(0)
    usage = pd.to_numeric(out.get("usage_proxy"), errors="coerce").fillna(0)
    fg3_rate = pd.to_numeric(out.get("three_point_rate"), errors="coerce").fillna(0)
    blk = pd.to_numeric(out.get("blk_per_100"), errors="coerce").fillna(0)
    drb = pd.to_numeric(out.get("drb_per_100"), errors="coerce").fillna(0)
    stl = pd.to_numeric(out.get("stl_per_100"), errors="coerce").fillna(0)

    out["small_guard"] = height.lt(75)
    out["big_guard"] = height.between(75, 78, inclusive="both")
    out["wing"] = height.between(79, 81, inclusive="both")
    out["forward"] = height.between(82, 83, inclusive="both")
    out["center"] = height.ge(84)
    out["high_usage_creator"] = usage.ge(24)
    out["low_usage_spacer"] = usage.lt(16) & fg3_rate.ge(0.45)
    out["rim_protector"] = height.ge(81) & blk.ge(2.0)
    out["rebound_big"] = height.ge(81) & drb.ge(8.0)
    out["defensive_activity_guard"] = height.lt(79) & stl.ge(1.8)
    out["low_usage_defender"] = usage.lt(16) & (stl.ge(1.2) | blk.ge(1.0))
    return out


def build_player_features(
    box_player_game: pd.DataFrame,
    players: pd.DataFrame,
    *,
    season: str,
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    columns = [
        "player_id",
        "season",
        "as_of_date",
        "age",
        "height_inches",
        "weight_lbs",
        "bmi",
        "minutes",
        "games_played",
        "starter_rate",
        "usage_proxy",
    ] + [f"{stat}_per_100" for stat in COUNTING_STATS] + [
        "ts_pct",
        "efg_pct",
        "three_point_rate",
        "free_throw_rate",
        "assist_rate_approx",
        "turnover_rate_approx",
        "orb_pct_approx",
        "drb_pct_approx",
        "stl_rate_approx",
        "blk_rate_approx",
    ]
    if box_player_game.empty:
        return pd.DataFrame(columns=columns)

    as_of = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.max
    d = box_player_game.copy()
    d["game_date_dt"] = pd.to_datetime(d["game_date"], errors="coerce", format="mixed")
    d = d[(d["season"].astype(str).eq(season)) & (d["game_date_dt"] < as_of)].copy()
    if d.empty:
        return pd.DataFrame(columns=columns)

    agg_map = {stat: "sum" for stat in [*COUNTING_STATS, *EXTRA_AGG_STATS] if stat in d.columns}
    agg_map.update({"minutes": "sum", "starter_flag": "mean", "game_id": "nunique"})
    grouped = d.groupby("player_id", as_index=False).agg(agg_map)
    grouped = grouped.rename(columns={"game_id": "games_played", "starter_flag": "starter_rate"})
    grouped["possessions_proxy"] = grouped["minutes"] * 2.05
    poss = grouped["possessions_proxy"].clip(lower=1.0)

    for stat in COUNTING_STATS:
        if stat not in grouped.columns:
            grouped[stat] = 0.0
        grouped[f"{stat}_per_100"] = grouped[stat] / poss * 100.0

    grouped["usage_proxy"] = grouped[["fga_per_100", "fta_per_100", "tov_per_100"]].sum(axis=1)
    grouped["ts_pct"] = _safe_div(grouped["points"], 2.0 * (grouped["fga"] + 0.44 * grouped["fta"]))
    grouped["efg_pct"] = _safe_div(grouped.get("fgm", pd.Series(0, index=grouped.index)) + 0.5 * grouped.get("fg3m", pd.Series(0, index=grouped.index)), grouped["fga"])
    grouped["three_point_rate"] = _safe_div(grouped["fg3a"], grouped["fga"])
    grouped["free_throw_rate"] = _safe_div(grouped["fta"], grouped["fga"])
    grouped["assist_rate_approx"] = grouped["ast_per_100"]
    grouped["turnover_rate_approx"] = _safe_div(grouped["tov"], grouped["fga"] + 0.44 * grouped["fta"] + grouped["tov"]) * 100.0
    grouped["orb_pct_approx"] = grouped["orb_per_100"]
    grouped["drb_pct_approx"] = grouped["drb_per_100"]
    grouped["stl_rate_approx"] = grouped["stl_per_100"]
    grouped["blk_rate_approx"] = grouped["blk_per_100"]

    bio = players.copy()
    out = grouped.merge(bio, on="player_id", how="left")
    as_of_for_age = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp(f"{season[:4]}-12-31")
    out["age"] = _age_years(out.get("birthdate", pd.Series(index=out.index)), as_of_for_age)
    out["height_inches"] = pd.to_numeric(out.get("height_inches"), errors="coerce").fillna(0.0)
    out["weight_lbs"] = pd.to_numeric(out.get("weight_lbs"), errors="coerce").fillna(0.0)
    out["bmi"] = _safe_div(out["weight_lbs"] * 703.0, out["height_inches"] ** 2)
    out["season"] = season
    out["as_of_date"] = as_of_date or ""
    out = add_archetypes(out)
    return out.sort_values("player_id").reset_index(drop=True)


def feature_matrix(features: pd.DataFrame) -> np.ndarray:
    if features.empty:
        return np.empty((0, len(FEATURE_COLUMNS)), dtype=float)
    matrix = features.copy()
    for column in FEATURE_COLUMNS:
        if column not in matrix.columns:
            matrix[column] = 0.0
    return matrix[FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], 0.0).fillna(0.0).to_numpy(dtype=float)
