from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def regression_metrics(actual: np.ndarray, predicted: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    if not mask.any():
        return {"rmse": float("nan"), "mae": float("nan"), "weighted_rmse": float("nan")}
    a = a[mask]
    p = p[mask]
    err = p - a
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    if weights is not None:
        w = np.asarray(weights, dtype=float)[mask]
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        weighted_rmse = float(np.sqrt(np.average(err**2, weights=w)))
    else:
        weighted_rmse = rmse
    return {"rmse": rmse, "mae": mae, "weighted_rmse": weighted_rmse}


def compare_model_predictions(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["season", "model", "rmse", "mae", "weighted_rmse", "n"])
    metrics_rows: list[dict[str, Any]] = []
    for (season, model), group in df.groupby(["season", "model"], dropna=False):
        metrics = regression_metrics(
            group["actual"].to_numpy(dtype=float),
            group["predicted"].to_numpy(dtype=float),
            group["weight"].to_numpy(dtype=float) if "weight" in group else None,
        )
        metrics_rows.append({"season": season, "model": model, **metrics, "n": int(len(group))})
    return pd.DataFrame(metrics_rows).sort_values(["season", "weighted_rmse", "model"], kind="stable").reset_index(drop=True)


def accepted_model(metrics: pd.DataFrame, candidate: str = "xrapm") -> tuple[bool, str]:
    if metrics.empty or candidate not in set(metrics["model"]):
        return False, "candidate metrics missing"
    required_baselines = {"classic_rapm", "box_only_prior", "previous_season_baseline"}
    present_models = set(metrics["model"].dropna().astype(str))
    missing = sorted(required_baselines - present_models)
    if missing:
        return False, f"missing required baselines: {', '.join(missing)}"
    season_winners = metrics.sort_values("weighted_rmse").groupby("season", as_index=False).first()
    wins = int(season_winners["model"].eq(candidate).sum())
    seasons = int(season_winners["season"].nunique())
    if seasons == 0:
        return False, "no validation seasons"
    if wins / seasons < 0.5:
        return False, f"{candidate} won {wins}/{seasons} validation seasons"
    avg = metrics.groupby("model")["weighted_rmse"].mean().sort_values()
    if avg.index[0] != candidate:
        return False, f"{candidate} did not have best average weighted RMSE"
    candidate_avg = float(avg.loc[candidate])
    for baseline in sorted(required_baselines):
        baseline_avg = float(avg.loc[baseline])
        if not candidate_avg < baseline_avg:
            return False, f"{candidate} did not beat {baseline} on average weighted RMSE"
    return True, f"{candidate} accepted: won {wins}/{seasons} seasons and beat all required baselines on average weighted RMSE"
