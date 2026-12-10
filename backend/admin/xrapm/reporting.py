from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def coefficients_to_player_rows(
    *,
    season: str,
    player_index: dict[int, int],
    total: np.ndarray,
    offense: np.ndarray | None = None,
    defense: np.ndarray | None = None,
    raw_total: np.ndarray | None = None,
    raw_offense: np.ndarray | None = None,
    raw_defense: np.ndarray | None = None,
    prior_total: np.ndarray | None = None,
    prior_offense: np.ndarray | None = None,
    prior_defense: np.ndarray | None = None,
    uncertainty_total: np.ndarray | None = None,
    uncertainty_offense: np.ndarray | None = None,
    uncertainty_defense: np.ndarray | None = None,
    minutes_by_player: dict[int, float] | None = None,
    possessions_by_player: dict[int, float] | None = None,
    as_of_date: str = "",
    reliability_k: float = 2500.0,
) -> pd.DataFrame:
    inverse = {idx: pid for pid, idx in player_index.items()}
    total_arr = np.asarray(total, dtype=float)
    prior_arr = np.zeros_like(total_arr) if prior_total is None else np.asarray(prior_total, dtype=float)
    prior_off_arr = prior_arr / 2.0 if prior_offense is None else np.asarray(prior_offense, dtype=float)
    prior_def_arr = prior_arr / 2.0 if prior_defense is None else np.asarray(prior_defense, dtype=float)
    off_arr = total_arr / 2.0 if offense is None else np.asarray(offense, dtype=float)
    def_arr = total_arr - off_arr if defense is None else np.asarray(defense, dtype=float)
    raw_total_arr = total_arr if raw_total is None else np.asarray(raw_total, dtype=float)
    raw_off_arr = off_arr if raw_offense is None else np.asarray(raw_offense, dtype=float)
    raw_def_arr = def_arr if raw_defense is None else np.asarray(raw_defense, dtype=float)
    unc_total_arr = np.full_like(total_arr, np.nan) if uncertainty_total is None else np.asarray(uncertainty_total, dtype=float)
    unc_off_arr = unc_total_arr / np.sqrt(2.0) if uncertainty_offense is None else np.asarray(uncertainty_offense, dtype=float)
    unc_def_arr = unc_total_arr / np.sqrt(2.0) if uncertainty_defense is None else np.asarray(uncertainty_defense, dtype=float)

    rows: list[dict[str, Any]] = []
    for idx in range(len(total_arr)):
        player_id = int(inverse[idx])
        minutes = float((minutes_by_player or {}).get(player_id, 0.0))
        possessions = float((possessions_by_player or {}).get(player_id, 0.0))
        reliability = possessions / (possessions + reliability_k) if possessions > 0 else 0.0
        uncertainty = float(unc_total_arr[idx])
        rows.append(
            {
                "player_id": player_id,
                "season": season,
                "as_of_date": as_of_date,
                "minutes": minutes,
                "possessions": possessions,
                "reliability": float(reliability),
                "prior_ORAPM": float(prior_off_arr[idx]),
                "prior_DRAPM": float(prior_def_arr[idx]),
                "prior_RAPM": float(prior_arr[idx]),
                "raw_ORAPM": float(raw_off_arr[idx]),
                "raw_DRAPM": float(raw_def_arr[idx]),
                "raw_RAPM": float(raw_total_arr[idx]),
                "xORAPM": float(off_arr[idx]),
                "xDRAPM": float(def_arr[idx]),
                "xRAPM": float(total_arr[idx]),
                "uncertainty_ORAPM": float(unc_off_arr[idx]),
                "uncertainty_DRAPM": float(unc_def_arr[idx]),
                "uncertainty_RAPM": uncertainty,
                "xRAPM_low_95": float(total_arr[idx] - 1.96 * uncertainty),
                "xRAPM_high_95": float(total_arr[idx] + 1.96 * uncertainty),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["offensive_percentile"] = out["xORAPM"].rank(pct=True) * 100.0
    out["defensive_percentile"] = out["xDRAPM"].rank(pct=True) * 100.0
    out["total_percentile"] = out["xRAPM"].rank(pct=True) * 100.0
    return out.sort_values("xRAPM", ascending=False, kind="stable").reset_index(drop=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
