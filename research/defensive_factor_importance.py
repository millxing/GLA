#!/usr/bin/env python3
"""
Relative importance of the four factors for defensive rating.

This is a research script. It does not change backend or frontend logic.
It reads the season CSVs in the NBA_Data repo and writes tables to
research/outputs/defensive_factor_importance/.

Factor definitions are the same as backend/services/calculations.py:
    eFG%   = (FGM + 0.5 * FG3M) / FGA
    BH%    = 100 - TOV / actual possessions
    OREB%  = OREB / (OREB + opponent DREB)
    FT rate = FTM / FGA

All four factors here are the OPPONENT's values against the defense.
A higher value is always worse for the defense.

The study has five steps:
    1. Build one row per team per game (regular season only).
    2. Check how well the factors reproduce defensive rating by arithmetic.
    3. Season level: what separates good defenses from bad defenses.
    4. Game level: why a defense did well or badly in one game.
    5. Persistence: which factors carry forward (the predictive question).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPO_DIR = ROOT_DIR.parent / "NBA_Data"
DEFAULT_OUT_DIR = ROOT_DIR / "research" / "outputs" / "defensive_factor_importance"

FIRST_SEASON_START = 2000
LAST_COMPLETE_SEASON_START = 2025  # 2025-26. The 2026-27 season is in progress.

FACTORS = ["efg", "bh", "oreb", "ftr"]
FACTOR_LABELS = {
    "efg": "Opp eFG%",
    "bh": "Opp BH%",
    "oreb": "Opp OREB%",
    "ftr": "Opp FT rate",
}
# "oreb_n" is the rebound COUNT. "oreb" is the OREB% factor. Keep the names different.
COUNT_COLS = ["fgm", "fga", "fg3m", "ftm", "fta", "oreb_n", "tov", "pts", "poss", "def_dreb"]

ERAS = [
    ("2000-01 to 2008-09", 2000, 2008),
    ("2009-10 to 2016-17", 2009, 2016),
    ("2017-18 to 2025-26", 2017, 2025),
]

BOOTSTRAP_DRAWS = 1000
RNG_SEED = 20261202


# ---------------------------------------------------------------------------
# Step 1: data
# ---------------------------------------------------------------------------

def season_label(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def load_team_games(repo_dir: Path, start_years: Sequence[int]) -> pd.DataFrame:
    """One row per team per regular-season game, from the defense's view."""
    frames = []
    for start in start_years:
        season = season_label(start)
        logs = pd.read_csv(repo_dir / "team_game_logs" / f"team_game_logs_{season}.csv")
        adv = pd.read_csv(repo_dir / "box_score_advanced" / f"box_score_advanced_{season}.csv")
        # NBA Cup semifinals count in the regular-season record. The final does not.
        logs = logs[logs["game_type"].isin(["regular_season", "nba_cup_semi"])]
        merged = logs.merge(
            adv[["game_id", "possessions_home", "possessions_road"]], on="game_id", how="inner"
        )
        if len(merged) != len(logs):
            raise ValueError(f"{season}: {len(logs) - len(merged)} games have no possession data")

        for defense, offense in (("home", "road"), ("road", "home")):
            frames.append(pd.DataFrame({
                "game_id": merged["game_id"].astype(str).str.zfill(10),
                "game_date": pd.to_datetime(merged["game_date"], format="mixed"),
                "season": season,
                "season_start": start,
                "team_id": merged[f"team_id_{defense}"],
                "team": merged[f"team_abbreviation_{defense}"],
                "opp_team_id": merged[f"team_id_{offense}"],
                "is_home": defense == "home",
                "fgm": merged[f"fgm_{offense}"],
                "fga": merged[f"fga_{offense}"],
                "fg3m": merged[f"fg3m_{offense}"],
                "ftm": merged[f"ftm_{offense}"],
                "fta": merged[f"fta_{offense}"],
                "oreb_n": merged[f"oreb_{offense}"],
                "tov": merged[f"tov_{offense}"],
                "pts": merged[f"pts_{offense}"],
                "poss": merged[f"possessions_{offense}"],
                "def_dreb": merged[f"dreb_{defense}"],
            }))
    games = pd.concat(frames, ignore_index=True)
    games = games.sort_values(["season_start", "team_id", "game_date", "game_id"]).reset_index(drop=True)
    return add_factors(games)


def add_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Add the four factors and defensive rating from count columns (0-100 scale)."""
    out = df.copy()
    out["efg"] = (out["fgm"] + 0.5 * out["fg3m"]) / out["fga"] * 100
    out["bh"] = 100 - out["tov"] / out["poss"] * 100
    out["oreb"] = out["oreb_n"] / (out["oreb_n"] + out["def_dreb"]) * 100
    out["ftr"] = out["ftm"] / out["fga"] * 100
    out["drtg"] = out["pts"] / out["poss"] * 100
    return out


def aggregate(games: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Sum the counts by group, then compute factors from the totals."""
    sums = games.groupby(keys, as_index=False)[COUNT_COLS].sum()
    sums["n_games"] = games.groupby(keys).size().values
    return add_factors(sums)


def center_by(df: pd.DataFrame, cols: Sequence[str], keys: List[str]) -> pd.DataFrame:
    """Subtract the group mean from each column."""
    return df[list(cols)] - df.groupby(keys)[list(cols)].transform("mean")


# ---------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------

def ols(X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    # numpy on Apple Silicon gives false overflow warnings for matrix products.
    # The results were checked against a second method and agree to 1e-15.
    with np.errstate(all="ignore"):
        resid = y - A @ beta
    sst = float(((y - y.mean()) ** 2).sum())
    return {
        "intercept": float(beta[0]),
        "coef": beta[1:],
        "r2": 1 - float((resid ** 2).sum()) / sst,
        "rmse": float(np.sqrt((resid ** 2).mean())),
    }


def r2_of(X: np.ndarray, y: np.ndarray) -> float:
    if X.shape[1] == 0:
        return 0.0
    return float(ols(X, y)["r2"])


def lmg_shares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Shapley (LMG) split of R-squared. Each factor gets its average gain in
    R-squared over all orders in which the factors can enter the model.
    The shares add up to the full-model R-squared.
    """
    p = X.shape[1]
    r2_cache: Dict[frozenset, float] = {}
    for size in range(p + 1):
        for subset in itertools.combinations(range(p), size):
            r2_cache[frozenset(subset)] = r2_of(X[:, list(subset)], y)
    shares = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            weight = math.factorial(size) * math.factorial(p - size - 1) / math.factorial(p)
            for subset in itertools.combinations(others, size):
                s = frozenset(subset)
                shares[j] += weight * (r2_cache[s | {j}] - r2_cache[s])
    return shares


def importance_table(df: pd.DataFrame, y_col: str, x_cols: Sequence[str],
                     rng: np.random.Generator | None = None, draws: int = 0) -> pd.DataFrame:
    """Coefficient, spread, points per 1 SD, and LMG share for each factor."""
    X = df[list(x_cols)].to_numpy(float)
    y = df[y_col].to_numpy(float)
    fit = ols(X, y)
    sd = X.std(axis=0, ddof=1)
    shares = lmg_shares(X, y)
    table = pd.DataFrame({
        "factor": [FACTOR_LABELS.get(c, c) for c in x_cols],
        "coef_pts_per_1pt": fit["coef"],
        "sd_of_factor": sd,
        "pts_per_100_for_1sd": fit["coef"] * sd,
        "lmg_r2": shares,
        "share_of_explained_pct": shares / shares.sum() * 100,
    })
    if rng is not None and draws > 0:
        boot = np.empty((draws, len(x_cols)))
        n = len(df)
        for i in range(draws):
            idx = rng.integers(0, n, n)
            s = lmg_shares(X[idx], y[idx])
            boot[i] = s / s.sum() * 100
        table["share_ci_low"] = np.percentile(boot, 2.5, axis=0)
        table["share_ci_high"] = np.percentile(boot, 97.5, axis=0)
    table.attrs["r2"] = fit["r2"]
    table.attrs["rmse"] = fit["rmse"]
    table.attrs["n"] = len(df)
    table.attrs["sd_y"] = float(y.std(ddof=1))
    return table


# ---------------------------------------------------------------------------
# Step 2: arithmetic (structural) model
# ---------------------------------------------------------------------------

def league_constants(games: pd.DataFrame) -> pd.DataFrame:
    """Per-season league constants that the structural formula needs."""
    lg = games.groupby("season_start")[["fg3m", "fga", "ftm", "fta"]].sum()
    return pd.DataFrame({
        "three_bonus": 0.5 * lg["fg3m"] / lg["fga"],   # eFG% minus FG%, as a proportion
        "ft_pct": lg["ftm"] / lg["fta"],
    })


def structural_drtg(factors: np.ndarray, three_bonus: np.ndarray, ft_pct: np.ndarray,
                    miss_scale: float, ft_weight: float) -> np.ndarray:
    """
    Defensive rating from the four factors only.

    Points per possession = (shots per possession) * (points per shot), where
        points per shot      = 2 * eFG + FT rate                     (exact)
        shots per possession = BH / (1 - a * OREB * miss rate + k * FTA per FGA)

    The second line comes from: possessions = FGA - OREB + TOV + k * FTA.
    'a' (miss_scale) and 'k' (ft_weight) are the only fitted numbers.
    """
    efg, bh, oreb, ftr = (factors[:, i] / 100 for i in range(4))
    miss_rate = 1 - (efg - three_bonus)
    fta_per_fga = ftr / ft_pct
    shots_per_poss = bh / (1 - miss_scale * oreb * miss_rate + ft_weight * fta_per_fga)
    return 100 * shots_per_poss * (2 * efg + ftr)


def fit_structural(df: pd.DataFrame, consts: pd.DataFrame) -> Dict[str, float]:
    tb = consts.loc[df["season_start"], "three_bonus"].to_numpy()
    fp = consts.loc[df["season_start"], "ft_pct"].to_numpy()
    X = df[FACTORS].to_numpy(float)

    def model(_x, a, k):
        return structural_drtg(X, tb, fp, a, k)

    (a, k), _ = curve_fit(model, None, df["drtg"].to_numpy(float), p0=[1.0, 0.44])
    return {"miss_scale": float(a), "ft_weight": float(k)}


def predict_structural(df: pd.DataFrame, consts: pd.DataFrame, params: Dict[str, float],
                       factors: np.ndarray | None = None) -> np.ndarray:
    tb = consts.loc[df["season_start"], "three_bonus"].to_numpy()
    fp = consts.loc[df["season_start"], "ft_pct"].to_numpy()
    X = df[FACTORS].to_numpy(float) if factors is None else factors
    return structural_drtg(X, tb, fp, params["miss_scale"], params["ft_weight"])


def centered_fit_stats(actual: np.ndarray, predicted: np.ndarray, groups: pd.Series) -> Dict[str, float]:
    """R-squared and RMSE after the season mean is removed from both series."""
    a = actual - pd.Series(actual).groupby(groups.values).transform("mean").to_numpy()
    p = predicted - pd.Series(predicted).groupby(groups.values).transform("mean").to_numpy()
    resid = a - p
    return {"r2": 1 - float((resid ** 2).sum()) / float((a ** 2).sum()),
            "rmse": float(np.sqrt((resid ** 2).mean()))}


def model_comparison(df: pd.DataFrame, consts: pd.DataFrame, level: str) -> tuple[pd.DataFrame, Dict[str, float]]:
    """Compare linear, linear + interactions, and structural models."""
    rel = center_by(df, FACTORS + ["drtg"], ["season_start"])
    y = rel["drtg"].to_numpy()
    X = rel[FACTORS].to_numpy()

    linear = ols(X, y)

    # The two interactions that the arithmetic says must exist.
    oreb_x_miss = center_by(
        pd.DataFrame({"v": df["oreb"] * (100 - df["efg"]) / 100, "season_start": df["season_start"]}),
        ["v"], ["season_start"])["v"].to_numpy()
    tov_x_efg = center_by(
        pd.DataFrame({"v": (100 - df["bh"]) * df["efg"] / 100, "season_start": df["season_start"]}),
        ["v"], ["season_start"])["v"].to_numpy()
    with_inter = ols(np.column_stack([X, oreb_x_miss, tov_x_efg]), y)

    params = fit_structural(df, consts)
    structural = centered_fit_stats(df["drtg"].to_numpy(float),
                                    predict_structural(df, consts, params), df["season_start"])

    rows = [
        {"level": level, "model": "Linear, 4 factors", "fitted_numbers": 4,
         "r2": linear["r2"], "rmse_pts_per_100": linear["rmse"]},
        {"level": level, "model": "Linear + 2 interaction terms", "fitted_numbers": 6,
         "r2": with_inter["r2"], "rmse_pts_per_100": with_inter["rmse"]},
        {"level": level, "model": "Arithmetic formula", "fitted_numbers": 2,
         "r2": structural["r2"], "rmse_pts_per_100": structural["rmse"]},
    ]
    return pd.DataFrame(rows), params


# ---------------------------------------------------------------------------
# Interaction check: Shapley values on the arithmetic formula
# ---------------------------------------------------------------------------

def shapley_on_formula(df: pd.DataFrame, consts: pd.DataFrame, params: Dict[str, float]) -> pd.DataFrame:
    """
    For each team-season, split (formula value - league-average value) between
    the four factors. Each interaction effect is divided equally between the
    factors involved. Also return the main effect of each factor alone.
    """
    X = df[FACTORS].to_numpy(float)
    base = df.groupby("season_start")[FACTORS].transform("mean").to_numpy(float)
    p = len(FACTORS)

    def value(subset: frozenset) -> np.ndarray:
        mixed = base.copy()
        for j in subset:
            mixed[:, j] = X[:, j]
        return predict_structural(df, consts, params, factors=mixed)

    cache = {frozenset(s): value(frozenset(s))
             for size in range(p + 1) for s in itertools.combinations(range(p), size)}

    out = {}
    empty = frozenset()
    for j, name in enumerate(FACTORS):
        phi = np.zeros(len(df))
        others = [k for k in range(p) if k != j]
        for size in range(p):
            weight = math.factorial(size) * math.factorial(p - size - 1) / math.factorial(p)
            for subset in itertools.combinations(others, size):
                s = frozenset(subset)
                phi += weight * (cache[s | {j}] - cache[s])
        out[f"shapley_{name}"] = phi
        out[f"main_{name}"] = cache[frozenset({j})] - cache[empty]
    out["formula_total"] = cache[frozenset(range(p))] - cache[empty]
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# Step 5: persistence
# ---------------------------------------------------------------------------

def half_tables(games: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Team-season factors in two halves. mode = 'odd_even' or 'first_second'."""
    g = games.copy()
    order = g.groupby(["season_start", "team_id"]).cumcount()
    size = g.groupby(["season_start", "team_id"])["game_id"].transform("size")
    if mode == "odd_even":
        g["half"] = np.where(order % 2 == 0, "a", "b")
    else:
        g["half"] = np.where(order < size // 2, "a", "b")
    agg = aggregate(g, ["season_start", "team_id", "half"])
    cols = FACTORS + ["drtg"]
    agg[cols] = center_by(agg, cols, ["season_start", "half"])
    wide = agg.pivot(index=["season_start", "team_id"], columns="half", values=cols)
    wide.columns = [f"{c}_{h}" for c, h in wide.columns]
    return wide.reset_index()


def loso_r2(df: pd.DataFrame, x_cols: Sequence[str], y_col: str) -> float:
    """Leave-one-season-out R-squared: fit on all other seasons, test on one."""
    preds = np.empty(len(df))
    seasons = df["season_start"].to_numpy()
    X = df[list(x_cols)].to_numpy(float)
    y = df[y_col].to_numpy(float)
    for s in np.unique(seasons):
        test = seasons == s
        fit = ols(X[~test], y[~test])
        with np.errstate(all="ignore"):
            preds[test] = fit["intercept"] + X[test] @ fit["coef"]
    return 1 - float(((y - preds) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(repo_dir: Path, out_dir: Path, first_start: int = FIRST_SEASON_START,
        last_start: int = LAST_COMPLETE_SEASON_START) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    results: Dict[str, object] = {}

    # ---- Step 1 ----
    start_years = list(range(first_start, last_start + 1))
    games = load_team_games(repo_dir, start_years)
    seasons = aggregate(games, ["season_start", "team_id"])
    seasons["season"] = seasons["season_start"].map(season_label)
    team_names = games.groupby(["season_start", "team_id"])["team"].last().reset_index()
    seasons = seasons.merge(team_names, on=["season_start", "team_id"])
    consts = league_constants(games)

    exact = 100 * games["fga"] / games["poss"] * (2 * games["efg"] / 100 + games["ftr"] / 100)
    results["data"] = {
        "team_game_rows": int(len(games)),
        "team_seasons": int(len(seasons)),
        "seasons": f"{season_label(start_years[0])} to {season_label(start_years[-1])}",
        "max_error_of_exact_points_identity": float((exact - games["drtg"]).abs().max()),
    }

    # ---- Step 2 ----
    cmp_game, params_game = model_comparison(games, consts, "Game")
    cmp_season, params_season = model_comparison(seasons, consts, "Team-season")
    comparison = pd.concat([cmp_season, cmp_game], ignore_index=True)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    results["structural_params"] = {"game": params_game, "team_season": params_season}

    # ---- Step 3 ----
    season_rel = seasons.copy()
    season_rel[FACTORS + ["drtg"]] = center_by(seasons, FACTORS + ["drtg"], ["season_start"])
    season_tbl = importance_table(season_rel, "drtg", FACTORS, rng, BOOTSTRAP_DRAWS)
    season_tbl.to_csv(out_dir / "season_level_importance.csv", index=False)
    season_corr = season_rel[FACTORS + ["drtg"]].corr()
    season_corr.to_csv(out_dir / "season_level_correlations.csv")

    era_rows = []
    # The era table is only for eras that are fully inside the season range.
    eras_in_range = [e for e in ERAS if e[1] >= first_start and e[2] <= last_start]
    for label, lo, hi in eras_in_range:
        sub = season_rel[(season_rel["season_start"] >= lo) & (season_rel["season_start"] <= hi)]
        t = importance_table(sub, "drtg", FACTORS)
        t.insert(0, "era", label)
        t["r2"] = t.attrs["r2"]
        t["n_team_seasons"] = t.attrs["n"]
        era_rows.append(t)
    eras = pd.concat(era_rows, ignore_index=True) if era_rows else pd.DataFrame()
    if era_rows:
        eras.to_csv(out_dir / "season_level_importance_by_era.csv", index=False)

    rolling_rows = []
    for end in range(first_start + 4, last_start + 1):
        sub = season_rel[(season_rel["season_start"] >= end - 4) & (season_rel["season_start"] <= end)]
        t = importance_table(sub, "drtg", FACTORS)
        t.insert(0, "window_end", season_label(end))
        rolling_rows.append(t)
    rolling = pd.concat(rolling_rows, ignore_index=True)
    rolling.to_csv(out_dir / "season_level_importance_rolling5.csv", index=False)

    # ---- Interactions at season level ----
    shap = shapley_on_formula(seasons, consts, params_season)
    y_rel = season_rel["drtg"].to_numpy()
    lin_coef = season_tbl["coef_pts_per_1pt"].to_numpy()
    inter_rows = []
    for j, name in enumerate(FACTORS):
        linear_part = lin_coef[j] * season_rel[name].to_numpy()
        phi = shap[f"shapley_{name}"].to_numpy()
        main = shap[f"main_{name}"].to_numpy()
        inter_rows.append({
            "factor": FACTOR_LABELS[name],
            "share_linear_pct": np.cov(linear_part, y_rel)[0, 1] / y_rel.var(ddof=1) * 100,
            "share_formula_shapley_pct": np.cov(phi, y_rel)[0, 1] / y_rel.var(ddof=1) * 100,
            "corr_linear_vs_shapley": float(np.corrcoef(linear_part, phi)[0, 1]),
            "sd_of_interaction_part_pts": float((phi - main).std(ddof=1)),
        })
    interactions = pd.DataFrame(inter_rows)
    interactions.to_csv(out_dir / "interaction_check.csv", index=False)
    main_sum = sum(shap[f"main_{n}"] for n in FACTORS)
    results["interactions"] = {
        "sd_of_all_interaction_effects_pts_per_100": float((shap["formula_total"] - main_sum).std(ddof=1)),
        "sd_of_team_season_drtg_pts_per_100": float(y_rel.std(ddof=1)),
    }

    # ---- Step 4 ----
    game_rel = games.copy()
    game_rel[FACTORS + ["drtg"]] = center_by(games, FACTORS + ["drtg"], ["season_start"])
    game_tbl = importance_table(game_rel, "drtg", FACTORS)

    # Opponent adjustment: subtract what this opponent's offense does in its
    # other games of the same season (leave this game out).
    off_tot = games.groupby(["season_start", "opp_team_id"])[COUNT_COLS].transform("sum")
    loo = add_factors((off_tot - games[COUNT_COLS]).assign(
        season_start=games["season_start"]))
    game_adj = games.copy()
    for c in FACTORS + ["drtg"]:
        game_adj[c] = games[c] - loo[c]
    game_adj[FACTORS + ["drtg"]] = center_by(game_adj, FACTORS + ["drtg"], ["season_start"])
    game_adj_tbl = importance_table(game_adj, "drtg", FACTORS)

    # Within-team: each game relative to the team's own season average.
    game_within = game_adj.copy()
    game_within[FACTORS + ["drtg"]] = center_by(game_adj, FACTORS + ["drtg"], ["season_start", "team_id"])
    game_within_tbl = importance_table(game_within, "drtg", FACTORS)

    game_rows = []
    for label, t in (("Season-centered", game_tbl),
                     ("Opponent-adjusted", game_adj_tbl),
                     ("Opponent-adjusted, within team", game_within_tbl)):
        t = t.copy()
        t.insert(0, "version", label)
        t["r2"] = t.attrs["r2"]
        game_rows.append(t)
    game_all = pd.concat(game_rows, ignore_index=True)
    game_all.to_csv(out_dir / "game_level_importance.csv", index=False)

    between = game_adj.groupby(["season_start", "team_id"])["drtg"].transform("mean")
    results["game_level"] = {
        "sd_of_game_drtg": float(game_adj["drtg"].std(ddof=1)),
        "share_of_game_variance_between_teams_pct": float(between.var(ddof=1) / game_adj["drtg"].var(ddof=1) * 100),
    }

    # ---- Step 5 ----
    cols = FACTORS + ["drtg"]
    odd_even = half_tables(games, "odd_even")
    seasons_next = season_rel[["season_start", "team_id"] + cols].copy()
    seasons_next["season_start"] -= 1
    yoy = season_rel[["season_start", "team_id"] + cols].merge(
        seasons_next, on=["season_start", "team_id"], suffixes=("", "_next"))

    persist_rows = []
    for c in cols:
        r_half = float(np.corrcoef(odd_even[f"{c}_a"], odd_even[f"{c}_b"])[0, 1])
        persist_rows.append({
            "measure": FACTOR_LABELS.get(c, "Defensive rating"),
            "odd_even_half_corr": r_half,
            "full_season_reliability": 2 * r_half / (1 + r_half),
            "year_to_year_corr": float(np.corrcoef(yoy[c], yoy[f"{c}_next"])[0, 1]),
        })
    persistence = pd.DataFrame(persist_rows)
    persistence.to_csv(out_dir / "persistence.csv", index=False)
    results["persistence_n"] = {"team_seasons": int(len(odd_even)), "year_pairs": int(len(yoy))}

    halves = half_tables(games, "first_second")
    x_first = [f"{c}_a" for c in FACTORS]
    pred_tbl = importance_table(halves, "drtg_b", x_first, rng, BOOTSTRAP_DRAWS)
    pred_tbl["factor"] = [FACTOR_LABELS[c] for c in FACTORS]
    # Same-half fit gives the coefficient with no time gap, for comparison.
    same_half = ols(halves[x_first].to_numpy(float), halves["drtg_a"].to_numpy(float))
    pred_tbl["same_half_coef"] = same_half["coef"]
    pred_tbl["carry_forward_ratio"] = pred_tbl["coef_pts_per_1pt"] / pred_tbl["same_half_coef"]

    # Simple predictive measure: (points for 1 SD now) x (share that is still
    # there in the second half). Uses the season-level exchange rates.
    first_second = np.array([np.corrcoef(halves[f"{c}_a"], halves[f"{c}_b"])[0, 1] for c in FACTORS])
    carried = pd.DataFrame({
        "factor": [FACTOR_LABELS[c] for c in FACTORS],
        "pts_per_100_for_1sd": season_tbl["pts_per_100_for_1sd"].to_numpy(),
        "first_to_second_half_corr": first_second,
    })
    carried["pts_carried_forward_for_1sd"] = carried["pts_per_100_for_1sd"] * carried["first_to_second_half_corr"]
    carried.to_csv(out_dir / "carried_forward.csv", index=False)
    pred_tbl.to_csv(out_dir / "predictive_importance.csv", index=False)
    results["predictive"] = {
        "r2_in_sample_four_factors": pred_tbl.attrs["r2"],
        "r2_leave_one_season_out_four_factors": loso_r2(halves, x_first, "drtg_b"),
        "r2_leave_one_season_out_first_half_drtg_only": loso_r2(halves, ["drtg_a"], "drtg_b"),
    }

    # ---- Save and print ----
    seasons_out = seasons[["season", "team"] + FACTORS + ["drtg", "n_games"]].copy()
    seasons_out.to_csv(out_dir / "team_season_defense.csv", index=False)
    results["fit"] = {
        "season_level_r2": season_tbl.attrs["r2"], "season_level_rmse": season_tbl.attrs["rmse"],
        "game_level_r2": game_tbl.attrs["r2"], "game_level_rmse": game_tbl.attrs["rmse"],
    }
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    print(json.dumps(results, indent=2))
    for title, table in (
        ("STEP 2: MODEL COMPARISON", comparison),
        ("STEP 3: SEASON LEVEL", season_tbl),
        ("STEP 3: CORRELATIONS BETWEEN FACTORS (season level)", season_corr.reset_index()),
        ("STEP 3: BY ERA", eras),
        ("INTERACTION CHECK (season level)", interactions),
        ("STEP 4: GAME LEVEL", game_all),
        ("STEP 5: PERSISTENCE", persistence),
        ("STEP 5: FIRST HALF -> SECOND HALF", pred_tbl),
        ("STEP 5: POINTS CARRIED FORWARD", carried),
    ):
        print(f"\n=== {title} ===")
        print(table.to_string(index=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR, help="Path to the NBA_Data repo")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Folder for the output tables")
    parser.add_argument("--first-season", type=int, default=FIRST_SEASON_START,
                        help="Start year of the first season, e.g. 2016 for 2016-17")
    parser.add_argument("--last-season", type=int, default=LAST_COMPLETE_SEASON_START,
                        help="Start year of the last season, e.g. 2025 for 2025-26")
    args = parser.parse_args()
    run(args.repo_dir, args.out_dir, args.first_season, args.last_season)


if __name__ == "__main__":
    main()
