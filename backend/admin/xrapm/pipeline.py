from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import sparse

from .canonical import (
    build_box_player_game,
    build_box_team_game,
    build_games,
    build_pbp_events,
    build_players,
)
from .design_matrix import build_offdef_possession_matrix, build_total_rapm_matrix
from .features import build_player_features, feature_matrix
from .lineups import LINEUP_RECONSTRUCTION_VERSION, reconstruct_game_lineups
from .loaders import (
    load_advanced_box,
    load_pbp,
    load_player_bios,
    load_team_logs,
    load_traditional_players,
    load_traditional_teams,
)
from .models import fit_box_prior_model, fit_classic_rapm, fit_prior_centered_xrapm, player_specific_lambdas
from .paths import artifact_path, ensure_parent, game_predictions_path, intermediate_path, player_outputs_path, report_path, rolling_outputs_path
from .possessions import parse_game_possessions
from .reporting import coefficients_to_player_rows, write_json
from .stints import SCORING_VERSION, build_game_stints, scoring_quality
from .validation import accepted_model, compare_model_predictions
from config import get_available_seasons


BASE_STAGES = {"canonical", "lineups", "possessions", "stints", "all"}
DEFAULT_BASE_LAMBDA = 10000.0
OFFDEF_LAMBDA_MULTIPLIER = 10.0


def _write_parquet(path: Path, df: pd.DataFrame, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        print(f"[xrapm] Skip existing: {path}")
        return
    ensure_parent(path)
    df.to_parquet(path, index=False, compression="zstd")
    print(f"[xrapm] Wrote {path} rows={len(df)}")


def _read_intermediate(repo_dir: Path, stage: str, season: str, *, phase: str, output_root: Optional[str]) -> pd.DataFrame:
    path = intermediate_path(repo_dir, stage, season, phase=phase, output_root_override=output_root)
    if not path.exists():
        raise FileNotFoundError(f"Missing xRAPM intermediate: {path}")
    frame = pd.read_parquet(path)
    if stage in {"stints", "possessions"} and not frame.empty:
        if "scoring_version" not in frame or not frame.scoring_version.eq(SCORING_VERSION).all() or "scoring_valid" not in frame:
            raise ValueError(f"Stale xRAPM scoring data: {path}; rebuild base with --stage all --overwrite")
    return frame


def build_xrapm_base(
    *,
    season: str,
    repo_dir: Path,
    phase: str = "regular",
    stage: str = "all",
    pbp_source: str = "auto",
    output_root: Optional[str] = None,
    overwrite: bool = False,
    max_games: Optional[int] = None,
) -> int:
    stage_norm = str(stage or "all").strip().lower()
    if stage_norm not in BASE_STAGES:
        raise ValueError(f"Invalid xRAPM stage: {stage}. Expected one of {sorted(BASE_STAGES)}")

    team_logs = load_team_logs(repo_dir, season)
    advanced = load_advanced_box(repo_dir, season)
    traditional_players = load_traditional_players(repo_dir, season)
    traditional_teams = load_traditional_teams(repo_dir, season)
    player_bios = load_player_bios(repo_dir)
    pbp, pbp_resolved_source, pbp_path = load_pbp(repo_dir, season, phase=phase, source=pbp_source)

    games = build_games(team_logs, season=season, phase=phase)
    if max_games is not None:
        games = games.head(max_games).copy()
    if games.empty:
        raise ValueError("No games selected for xRAPM build")
    players = build_players(player_bios)
    pbp_events = build_pbp_events(pbp, games)
    box_player_game = build_box_player_game(traditional_players)
    box_team_game = build_box_team_game(traditional_teams, advanced)

    metadata = {
        "season": season,
        "phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lineup_reconstruction_version": LINEUP_RECONSTRUCTION_VERSION,
        "scoring_version": SCORING_VERSION,
        "pbp_source": pbp_resolved_source,
        "pbp_path": str(pbp_path),
        "game_count": int(len(games)),
    }

    if stage_norm in {"canonical", "all"}:
        for name, df in {
            "games": games,
            "players": players,
            "pbp_events": pbp_events,
            "box_player_game": box_player_game,
            "box_team_game": box_team_game,
        }.items():
            _write_parquet(
                intermediate_path(repo_dir, name, season, phase=phase, output_root_override=output_root),
                df,
                overwrite,
            )

    if stage_norm == "canonical":
        write_json(artifact_path(repo_dir, "base_metadata", season, output_root_override=output_root), metadata)
        return 0

    lineup_frames: list[pd.DataFrame] = []
    possession_frames: list[pd.DataFrame] = []
    stint_frames: list[pd.DataFrame] = []
    for idx, game in games.iterrows():
        game_id = game["game_id"]
        game_events = pbp_events[pbp_events["game_id"].eq(game_id)].copy()
        game_box = box_player_game[box_player_game["game_id"].eq(game_id)].copy()
        lineups = reconstruct_game_lineups(
            game_events,
            game_box,
            game_id=game_id,
            season=season,
            home_team_id=int(game["home_team_id"]),
            away_team_id=int(game["away_team_id"]),
        )
        possessions = parse_game_possessions(
            game_events,
            lineups,
            game_id=game_id,
            season=season,
            home_team_id=int(game["home_team_id"]),
            away_team_id=int(game["away_team_id"]),
        )
        stints = build_game_stints(lineups, possessions, game_events, box_team_game)
        possessions["scoring_version"] = SCORING_VERSION
        lineup_frames.append(lineups)
        possession_frames.append(possessions)
        stint_frames.append(stints)
        if (idx + 1) % 100 == 0:
            print(f"[xrapm] Processed games={idx + 1}/{len(games)}")

    all_lineups = pd.concat(lineup_frames, ignore_index=True, sort=False) if lineup_frames else pd.DataFrame()
    all_possessions = pd.concat(possession_frames, ignore_index=True, sort=False) if possession_frames else pd.DataFrame()
    all_stints = pd.concat(stint_frames, ignore_index=True, sort=False) if stint_frames else pd.DataFrame()

    quality = scoring_quality(all_stints, games, all_possessions)
    metadata["scoring_quality"] = quality
    write_json(artifact_path(repo_dir, "base_metadata", season, output_root_override=output_root), metadata)
    print(f"[xrapm] Scoring quality: {json.dumps(quality)}")
    if quality["exact_match_share"] < 0.996 or (quality["margin_correlation"] is not None and quality["margin_correlation"] < 0.98):
        raise ValueError("Scoreboard targets fail official score reconciliation; see base metadata")

    if stage_norm in {"lineups", "all"}:
        _write_parquet(intermediate_path(repo_dir, "lineups", season, phase=phase, output_root_override=output_root), all_lineups, overwrite)
    if stage_norm in {"possessions", "all"}:
        _write_parquet(intermediate_path(repo_dir, "possessions", season, phase=phase, output_root_override=output_root), all_possessions, overwrite)
    if stage_norm in {"stints", "all"}:
        _write_parquet(intermediate_path(repo_dir, "stints", season, phase=phase, output_root_override=output_root), all_stints, overwrite)

    durations = (all_lineups["end_elapsed"] - all_lineups["start_elapsed"]) if not all_lineups.empty else pd.Series(dtype=float)
    valid_seconds = float(durations[all_lineups["valid_lineup"]].sum()) if not all_lineups.empty else 0.0
    metadata.update(
        {
            "lineup_total_seconds": float(durations.sum()),
            "lineup_valid_seconds": valid_seconds,
            "lineup_valid_time_share": valid_seconds / float(durations.sum()) if durations.sum() > 0 else None,
            "lineup_segments": int(len(all_lineups)),
            "invalid_lineup_segments": int((~all_lineups.get("valid_lineup", pd.Series(dtype=bool)).astype(bool)).sum()) if not all_lineups.empty else 0,
            "possessions": int(len(all_possessions)),
            "stints": int(len(all_stints)),
        }
    )
    write_json(artifact_path(repo_dir, "base_metadata", season, output_root_override=output_root), metadata)
    return 0


def _player_signal_maps(box_player_game: pd.DataFrame, player_index: dict[int, int]) -> tuple[dict[int, float], dict[int, float]]:
    minutes = box_player_game.groupby("player_id")["minutes"].sum().to_dict() if not box_player_game.empty else {}
    possessions = {int(pid): float(minutes.get(pid, 0.0)) * 2.05 for pid in player_index}
    return {int(k): float(v) for k, v in minutes.items()}, possessions


def _previous_season(season: str) -> Optional[str]:
    seasons = get_available_seasons()
    if season not in seasons:
        return None
    idx = seasons.index(season)
    if idx <= 0:
        return None
    return seasons[idx - 1]


def _feature_rows_for_season(
    repo_dir: Path,
    season: str,
    *,
    phase: str,
    output_root: Optional[str],
) -> pd.DataFrame:
    box = _read_intermediate(repo_dir, "box_player_game", season, phase=phase, output_root=output_root)
    players = _read_intermediate(repo_dir, "players", season, phase=phase, output_root=output_root)
    return build_player_features(box, players, season=season)


def _feature_rows_for_season_as_of(
    repo_dir: Path,
    season: str,
    *,
    phase: str,
    output_root: Optional[str],
    as_of_date: str,
) -> pd.DataFrame:
    box = _read_intermediate(repo_dir, "box_player_game", season, phase=phase, output_root=output_root)
    players = _read_intermediate(repo_dir, "players", season, phase=phase, output_root=output_root)
    return build_player_features(box, players, season=season, as_of_date=as_of_date)


def _stints_with_game_dates(
    repo_dir: Path,
    season: str,
    *,
    phase: str,
    output_root: Optional[str],
) -> pd.DataFrame:
    stints = _read_intermediate(repo_dir, "stints", season, phase=phase, output_root=output_root)
    games = _read_intermediate(repo_dir, "games", season, phase=phase, output_root=output_root)
    if stints.empty or games.empty:
        return stints.assign(game_date=pd.NaT)
    game_dates = games[["game_id", "game_date"]].copy()
    game_dates["game_date"] = pd.to_datetime(game_dates["game_date"], errors="coerce", format="mixed")
    return stints.merge(game_dates, on="game_id", how="left")


def _possessions_with_game_dates(
    repo_dir: Path,
    season: str,
    *,
    phase: str,
    output_root: Optional[str],
) -> pd.DataFrame:
    possessions = _read_intermediate(repo_dir, "possessions", season, phase=phase, output_root=output_root)
    games = _read_intermediate(repo_dir, "games", season, phase=phase, output_root=output_root)
    if possessions.empty or games.empty:
        return possessions.assign(game_date=pd.NaT)
    game_dates = games[["game_id", "game_date"]].copy()
    game_dates["game_date"] = pd.to_datetime(game_dates["game_date"], errors="coerce", format="mixed")
    return possessions.merge(game_dates, on="game_id", how="left")


def _box_before_date(
    repo_dir: Path,
    season: str,
    *,
    phase: str,
    output_root: Optional[str],
    as_of_date: str,
) -> pd.DataFrame:
    box = _read_intermediate(repo_dir, "box_player_game", season, phase=phase, output_root=output_root)
    if box.empty:
        return box
    out = box.copy()
    out["game_date_dt"] = pd.to_datetime(out.get("game_date"), errors="coerce", format="mixed")
    return out[out["game_date_dt"] < pd.Timestamp(as_of_date)].drop(columns=["game_date_dt"]).copy()


def _merge_current_and_fallback_features(current: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    if current.empty:
        return fallback.copy()
    if fallback.empty:
        return current.copy()
    current_ids = set(current["player_id"].astype(int))
    fallback_only = fallback[~fallback["player_id"].astype(int).isin(current_ids)].copy()
    return pd.concat([current, fallback_only], ignore_index=True, sort=False)


def _fit_box_prior_from_training(
    repo_dir: Path,
    train_seasons: list[str],
    *,
    phase: str,
    output_root: Optional[str],
    lambda_value: float,
) -> tuple[Any, dict[str, Any]]:
    feature_frames: list[pd.DataFrame] = []
    targets: list[float] = []
    skipped: list[dict[str, str]] = []
    for train_season in train_seasons:
        try:
            stints = _read_intermediate(repo_dir, "stints", train_season, phase=phase, output_root=output_root)
            features = _feature_rows_for_season(repo_dir, train_season, phase=phase, output_root=output_root)
        except FileNotFoundError:
            skipped.append({"season": train_season, "reason": "missing_intermediate"})
            continue
        x, y, weights, player_index = build_total_rapm_matrix(stints)
        if x.shape[0] == 0 or features.empty:
            skipped.append({"season": train_season, "reason": "empty_training_data"})
            continue
        coefs = fit_classic_rapm(x, y, weights=weights, player_index=player_index, lambda_value=lambda_value).coefficients
        coef_by_player = {pid: float(coefs[idx]) for pid, idx in player_index.items()}
        target_features = features[features["player_id"].isin(coef_by_player)].copy()
        if target_features.empty:
            skipped.append({"season": train_season, "reason": "no_feature_coef_overlap"})
            continue
        feature_frames.append(target_features)
        targets.extend(float(coef_by_player[int(pid)]) for pid in target_features["player_id"].tolist())

    if not feature_frames or len(targets) < 3:
        return None, {"available": False, "training_rows": len(targets), "skipped": skipped}
    train_features = pd.concat(feature_frames, ignore_index=True, sort=False)
    model = fit_box_prior_model(feature_matrix(train_features), np.asarray(targets, dtype=float), model_type="ridge")
    return model, {"available": True, "training_rows": len(targets), "skipped": skipped}


def _predict_prior_for_player_index(
    model: Any,
    features: pd.DataFrame,
    player_index: dict[int, int],
) -> np.ndarray:
    prior = np.zeros(len(player_index), dtype=float)
    if model is None or features.empty:
        return prior
    preds = np.nan_to_num(model.predict(feature_matrix(features)), nan=0.0, posinf=0.0, neginf=0.0)
    for player_id, pred in zip(features["player_id"].tolist(), preds):
        idx = player_index.get(int(player_id))
        if idx is not None:
            prior[idx] = float(pred)
    return prior


def _offdef_arrays_for_total_index(
    coefficients: np.ndarray,
    offdef_player_index: dict[int, int],
    total_player_index: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    offense = np.zeros(len(total_player_index), dtype=float)
    defense = np.zeros(len(total_player_index), dtype=float)
    n = len(offdef_player_index)
    for player_id, total_idx in total_player_index.items():
        offdef_idx = offdef_player_index.get(int(player_id))
        if offdef_idx is None:
            continue
        offense[total_idx] = float(coefficients[offdef_idx])
        defense[total_idx] = float(coefficients[n + offdef_idx])
    return offense, defense


def _offdef_prior_for_player_index(
    total_prior: np.ndarray,
    offdef_player_index: dict[int, int],
    total_player_index: dict[int, int],
) -> np.ndarray:
    n = len(offdef_player_index)
    prior = np.zeros(n * 2, dtype=float)
    total_prior_arr = np.asarray(total_prior, dtype=float)
    for player_id, offdef_idx in offdef_player_index.items():
        total_idx = total_player_index.get(int(player_id))
        if total_idx is None:
            continue
        value = float(total_prior_arr[total_idx]) / 2.0
        prior[offdef_idx] = value
        prior[n + offdef_idx] = value
    return prior


def _offdef_lambdas_for_player_index(
    total_lambdas: np.ndarray,
    offdef_player_index: dict[int, int],
    total_player_index: dict[int, int],
) -> np.ndarray:
    n = len(offdef_player_index)
    out = np.full(n * 2, DEFAULT_BASE_LAMBDA * OFFDEF_LAMBDA_MULTIPLIER, dtype=float)
    total_lambda_arr = np.asarray(total_lambdas, dtype=float)
    for player_id, offdef_idx in offdef_player_index.items():
        total_idx = total_player_index.get(int(player_id))
        if total_idx is None:
            continue
        value = float(total_lambda_arr[total_idx]) * OFFDEF_LAMBDA_MULTIPLIER
        out[offdef_idx] = value
        out[n + offdef_idx] = value
    return out


def _signal_uncertainty(
    possessions: np.ndarray,
    lambdas: np.ndarray,
    *,
    base_lambda: float,
) -> np.ndarray:
    poss = np.asarray(possessions, dtype=float).clip(min=1.0)
    lam = np.asarray(lambdas, dtype=float).clip(min=1e-9)
    lambda_factor = np.sqrt(lam / max(float(base_lambda), 1e-9))
    sample_factor = 1.0 / np.sqrt(poss / 100.0)
    return np.clip(6.0 * lambda_factor * sample_factor, 0.25, 20.0)


def _season_range(start_season: str, end_season: str) -> list[str]:
    seasons = get_available_seasons()
    return [season for season in seasons if start_season <= season <= end_season]


def build_xrapm_range(
    *,
    start_season: str,
    end_season: str,
    repo_dir: Path,
    phase: str = "regular",
    stage: str = "all",
    pbp_source: str = "auto",
    output_root: Optional[str] = None,
    overwrite: bool = False,
    max_games: Optional[int] = None,
) -> int:
    failures: list[dict[str, str]] = []
    scoring_summaries: dict[str, Any] = {}
    for season in _season_range(start_season, end_season):
        print(f"[xrapm-range] Building {season} {phase} stage={stage}")
        try:
            rc = build_xrapm_base(
                season=season,
                repo_dir=repo_dir,
                phase=phase,
                stage=stage,
                pbp_source=pbp_source,
                output_root=output_root,
                overwrite=overwrite,
                max_games=max_games,
            )
        except Exception as exc:
            rc = 1
            failures.append({"season": season, "error": str(exc)})
        if rc != 0:
            failures.append({"season": season, "error": f"return_code={rc}"})
        meta_path = artifact_path(repo_dir, "base_metadata", season, output_root_override=output_root)
        if meta_path.exists():
            scoring_summaries[season] = json.loads(meta_path.read_text()).get("scoring_quality")
    summary = {
        "start_season": start_season,
        "end_season": end_season,
        "phase": phase,
        "stage": stage,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "failures": failures,
        "scoring_quality": scoring_summaries,
    }
    write_json(report_path(repo_dir, "range_build_summary.json", output_root_override=output_root), summary)
    return 1 if failures else 0


def train_xrapm_range(
    *,
    start_season: str,
    end_season: str,
    repo_dir: Path,
    phase: str = "regular",
    output_root: Optional[str] = None,
    lambda_value: float = DEFAULT_BASE_LAMBDA,
    overwrite: bool = False,
) -> int:
    failures: list[dict[str, str]] = []
    for season in _season_range(start_season, end_season):
        print(f"[xrapm-range] Training {season} {phase}")
        try:
            rc = train_xrapm(
                target_season=season,
                repo_dir=repo_dir,
                phase=phase,
                output_root=output_root,
                lambda_value=lambda_value,
                overwrite=overwrite,
            )
        except Exception as exc:
            rc = 1
            failures.append({"season": season, "error": str(exc)})
        if rc != 0:
            failures.append({"season": season, "error": f"return_code={rc}"})
    summary = {
        "start_season": start_season,
        "end_season": end_season,
        "phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "failures": failures,
    }
    write_json(report_path(repo_dir, "range_train_summary.json", output_root_override=output_root), summary)
    return 1 if failures else 0


def train_xrapm(
    *,
    target_season: str,
    repo_dir: Path,
    phase: str = "regular",
    output_root: Optional[str] = None,
    lambda_value: float = DEFAULT_BASE_LAMBDA,
    overwrite: bool = False,
) -> int:
    stints = _read_intermediate(repo_dir, "stints", target_season, phase=phase, output_root=output_root)
    possessions = _read_intermediate(repo_dir, "possessions", target_season, phase=phase, output_root=output_root)
    box_player_game = _read_intermediate(repo_dir, "box_player_game", target_season, phase=phase, output_root=output_root)
    players = _read_intermediate(repo_dir, "players", target_season, phase=phase, output_root=output_root)
    x, y, weights, player_index = build_total_rapm_matrix(stints)
    if x.shape[0] == 0:
        print(f"[xrapm] No trainable stint rows for {target_season}")
        return 1

    classic = fit_classic_rapm(x, y, weights=weights, player_index=player_index, lambda_value=lambda_value)
    features = build_player_features(box_player_game, players, season=target_season)
    minutes_by_player, possessions_by_player = _player_signal_maps(box_player_game, player_index)
    prior_model = None
    prior_metadata: dict[str, Any] = {"available": False, "training_rows": 0, "skipped": []}
    prev_season = _previous_season(target_season)
    if prev_season is not None:
        train_seasons = [season for season in get_available_seasons() if season < target_season]
        prior_model, prior_metadata = _fit_box_prior_from_training(
            repo_dir,
            train_seasons,
            phase=phase,
            output_root=output_root,
            lambda_value=lambda_value,
        )
    prior_features = pd.DataFrame()
    if prev_season is not None and prior_model is not None:
        try:
            prior_features = _feature_rows_for_season(repo_dir, prev_season, phase=phase, output_root=output_root)
        except FileNotFoundError:
            prior_features = pd.DataFrame()
    prior = _predict_prior_for_player_index(prior_model, prior_features, player_index)
    signal_minutes = np.asarray([minutes_by_player.get(pid, 0.0) for pid in sorted(player_index, key=player_index.get)], dtype=float)
    signal_poss = np.asarray([possessions_by_player.get(pid, 0.0) for pid in sorted(player_index, key=player_index.get)], dtype=float)
    lambdas = player_specific_lambdas(signal_minutes, signal_poss, base_lambda=lambda_value)
    uncertainty = _signal_uncertainty(signal_poss, lambdas, base_lambda=lambda_value)
    stint_xrapm = fit_prior_centered_xrapm(x, y, weights=weights, player_index=player_index, prior=prior, lambdas=lambdas)
    offdef_x, offdef_y, offdef_weights, offdef_player_index = build_offdef_possession_matrix(possessions)
    if offdef_x.shape[0] > 0:
        classic_offdef = fit_classic_rapm(
            offdef_x,
            offdef_y,
            weights=offdef_weights,
            player_index=offdef_player_index,
            lambda_value=lambda_value * OFFDEF_LAMBDA_MULTIPLIER,
        )
        offdef_prior = _offdef_prior_for_player_index(prior, offdef_player_index, player_index)
        offdef_lambdas = _offdef_lambdas_for_player_index(lambdas, offdef_player_index, player_index)
        xrapm_offdef = fit_prior_centered_xrapm(
            offdef_x,
            offdef_y,
            weights=offdef_weights,
            player_index=offdef_player_index,
            prior=offdef_prior,
            lambdas=offdef_lambdas,
        )
        raw_offense, raw_defense = _offdef_arrays_for_total_index(classic_offdef.coefficients, offdef_player_index, player_index)
        offense, defense = _offdef_arrays_for_total_index(xrapm_offdef.coefficients, offdef_player_index, player_index)
        xrapm_total = offense + defense
        split_method = "joint_offdef_possession"
    else:
        raw_offense = classic.coefficients / 2.0
        raw_defense = classic.coefficients - raw_offense
        offense = stint_xrapm.coefficients / 2.0
        defense = stint_xrapm.coefficients - offense
        xrapm_total = stint_xrapm.coefficients
        split_method = "total_halves_fallback"
    rows = coefficients_to_player_rows(
        season=target_season,
        player_index=player_index,
        total=xrapm_total,
        offense=offense,
        defense=defense,
        raw_total=classic.coefficients,
        raw_offense=raw_offense,
        raw_defense=raw_defense,
        prior_total=prior,
        uncertainty_total=uncertainty,
        minutes_by_player=minutes_by_player,
        possessions_by_player=possessions_by_player,
    )

    rows["scoring_version"] = SCORING_VERSION
    payload = {
        "scoring_version": SCORING_VERSION,
        "season": target_season,
        "phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(x.shape[0]),
        "offdef_row_count": int(offdef_x.shape[0]),
        "player_count": int(len(player_index)),
        "lambda": float(lambda_value),
        "offdef_lambda": float(lambda_value * OFFDEF_LAMBDA_MULTIPLIER),
        "classic_coefficients": {str(pid): float(classic.coefficients[idx]) for pid, idx in player_index.items()},
        "classic_offense_coefficients": {str(pid): float(raw_offense[idx]) for pid, idx in player_index.items()},
        "classic_defense_coefficients": {str(pid): float(raw_defense[idx]) for pid, idx in player_index.items()},
        "stint_xrapm_coefficients": {str(pid): float(stint_xrapm.coefficients[idx]) for pid, idx in player_index.items()},
        "xrapm_coefficients": {str(pid): float(xrapm_total[idx]) for pid, idx in player_index.items()},
        "prior_coefficients": {str(pid): float(prior[idx]) for pid, idx in player_index.items()},
        "xrapm_offense_coefficients": {str(pid): float(offense[idx]) for pid, idx in player_index.items()},
        "xrapm_defense_coefficients": {str(pid): float(defense[idx]) for pid, idx in player_index.items()},
        "split_method": split_method,
        "player_specific_lambdas": {str(pid): float(lambdas[idx]) for pid, idx in player_index.items()},
        "uncertainty_rapm": {str(pid): float(uncertainty[idx]) for pid, idx in player_index.items()},
        "prior_model": prior_metadata,
        "feature_player_count": int(len(features)),
    }
    artifact = artifact_path(repo_dir, "xrapm_model", target_season, output_root_override=output_root)
    if artifact.exists() and not overwrite:
        print(f"[xrapm] Model artifact already exists (use --overwrite): {artifact}")
        return 0
    write_json(artifact, payload)
    output_path = player_outputs_path(repo_dir, output_root_override=output_root)
    ensure_parent(output_path)
    if output_path.exists():
        existing = pd.read_parquet(output_path)
        existing = existing[~existing["season"].astype(str).eq(target_season)].copy()
        rows = pd.concat([existing, rows], ignore_index=True, sort=False)
    rows.to_parquet(output_path, index=False, compression="zstd")
    print(f"[xrapm] Wrote model artifact {artifact}")
    print(f"[xrapm] Wrote player outputs {output_path} rows={len(rows)}")
    return 0


def _snapshot_dates_for_season(
    games: pd.DataFrame,
    *,
    as_of_date: str = "",
    snapshot_frequency: str = "weekly",
    max_snapshots: Optional[int] = None,
) -> list[str]:
    if as_of_date:
        return [pd.Timestamp(as_of_date).strftime("%Y-%m-%d")]
    if games.empty:
        return []
    dates = (
        pd.to_datetime(games["game_date"], errors="coerce", format="mixed")
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if snapshot_frequency == "game-days":
        selected = dates
    elif snapshot_frequency == "month-start":
        selected = []
        seen: set[tuple[int, int]] = set()
        for date in dates:
            key = (int(date.year), int(date.month))
            if key not in seen:
                selected.append(date)
                seen.add(key)
    else:
        selected = []
        last: Optional[pd.Timestamp] = None
        for date in dates:
            if last is None or (date - last).days >= 7:
                selected.append(date)
                last = date
    if max_snapshots is not None:
        selected = selected[: max(0, int(max_snapshots))]
    return [pd.Timestamp(date).strftime("%Y-%m-%d") for date in selected]


def _fit_rolling_snapshot(
    *,
    target_season: str,
    as_of_date: str,
    repo_dir: Path,
    phase: str,
    output_root: Optional[str],
    lambda_value: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    seasons = get_available_seasons()
    prior_seasons = [season for season in seasons if season < target_season]
    target_date = pd.Timestamp(as_of_date)

    train_stint_frames: list[pd.DataFrame] = []
    train_possession_frames: list[pd.DataFrame] = []
    train_box_frames: list[pd.DataFrame] = []
    for season in prior_seasons:
        try:
            stints = _read_intermediate(repo_dir, "stints", season, phase=phase, output_root=output_root)
            possessions = _read_intermediate(repo_dir, "possessions", season, phase=phase, output_root=output_root)
            box = _read_intermediate(repo_dir, "box_player_game", season, phase=phase, output_root=output_root)
        except FileNotFoundError:
            continue
        if not stints.empty:
            train_stint_frames.append(stints)
        if not possessions.empty:
            train_possession_frames.append(possessions)
        if not box.empty:
            train_box_frames.append(box)

    try:
        current_stints = _stints_with_game_dates(repo_dir, target_season, phase=phase, output_root=output_root)
        current_possessions = _possessions_with_game_dates(repo_dir, target_season, phase=phase, output_root=output_root)
        current_box_before = _box_before_date(repo_dir, target_season, phase=phase, output_root=output_root, as_of_date=as_of_date)
    except FileNotFoundError:
        current_stints = pd.DataFrame()
        current_possessions = pd.DataFrame()
        current_box_before = pd.DataFrame()

    if not current_stints.empty and "game_date" in current_stints:
        current_stints = current_stints[current_stints["game_date"] < target_date].drop(columns=["game_date"]).copy()
    if not current_possessions.empty and "game_date" in current_possessions:
        current_possessions = current_possessions[current_possessions["game_date"] < target_date].drop(columns=["game_date"]).copy()
    if not current_stints.empty:
        train_stint_frames.append(current_stints)
    if not current_possessions.empty:
        train_possession_frames.append(current_possessions)
    if not current_box_before.empty:
        train_box_frames.append(current_box_before)

    if not train_stint_frames:
        return pd.DataFrame(), {
            "season": target_season,
            "as_of_date": as_of_date,
            "available": False,
            "reason": "missing_training_stints",
        }

    train_stints = pd.concat(train_stint_frames, ignore_index=True, sort=False)
    x, y, weights, player_index = build_total_rapm_matrix(train_stints)
    if x.shape[0] == 0:
        return pd.DataFrame(), {
            "season": target_season,
            "as_of_date": as_of_date,
            "available": False,
            "reason": "empty_design_matrix",
        }

    classic = fit_classic_rapm(x, y, weights=weights, player_index=player_index, lambda_value=lambda_value)
    prior_model, prior_metadata = _fit_box_prior_from_training(
        repo_dir,
        prior_seasons,
        phase=phase,
        output_root=output_root,
        lambda_value=lambda_value,
    )

    players = _read_intermediate(repo_dir, "players", target_season, phase=phase, output_root=output_root)
    current_features = build_player_features(current_box_before, players, season=target_season, as_of_date=as_of_date)
    fallback_features = pd.DataFrame()
    prev_season = _previous_season(target_season)
    if prev_season is not None:
        try:
            fallback_features = _feature_rows_for_season(repo_dir, prev_season, phase=phase, output_root=output_root)
        except FileNotFoundError:
            fallback_features = pd.DataFrame()
    prior_features = _merge_current_and_fallback_features(current_features, fallback_features)
    output_player_ids = set(prior_features["player_id"].astype(int).tolist()) if not prior_features.empty else set(player_index)
    prior = _predict_prior_for_player_index(prior_model, prior_features, player_index)

    train_box = pd.concat(train_box_frames, ignore_index=True, sort=False) if train_box_frames else pd.DataFrame()
    minutes_by_player, possessions_by_player = _player_signal_maps(train_box, player_index)
    signal_minutes = np.asarray([minutes_by_player.get(pid, 0.0) for pid in sorted(player_index, key=player_index.get)], dtype=float)
    signal_poss = np.asarray([possessions_by_player.get(pid, 0.0) for pid in sorted(player_index, key=player_index.get)], dtype=float)
    lambdas = player_specific_lambdas(signal_minutes, signal_poss, base_lambda=lambda_value)
    uncertainty = _signal_uncertainty(signal_poss, lambdas, base_lambda=lambda_value)
    stint_xrapm = fit_prior_centered_xrapm(x, y, weights=weights, player_index=player_index, prior=prior, lambdas=lambdas)

    if train_possession_frames:
        train_possessions = pd.concat(train_possession_frames, ignore_index=True, sort=False)
        offdef_x, offdef_y, offdef_weights, offdef_player_index = build_offdef_possession_matrix(train_possessions)
    else:
        offdef_x = sparse.csr_matrix((0, 0), dtype=float)
        offdef_y = np.asarray([], dtype=float)
        offdef_weights = np.asarray([], dtype=float)
        offdef_player_index = {}

    if offdef_x.shape[0] > 0:
        classic_offdef = fit_classic_rapm(
            offdef_x,
            offdef_y,
            weights=offdef_weights,
            player_index=offdef_player_index,
            lambda_value=lambda_value * OFFDEF_LAMBDA_MULTIPLIER,
        )
        offdef_prior = _offdef_prior_for_player_index(prior, offdef_player_index, player_index)
        offdef_lambdas = _offdef_lambdas_for_player_index(lambdas, offdef_player_index, player_index)
        xrapm_offdef = fit_prior_centered_xrapm(
            offdef_x,
            offdef_y,
            weights=offdef_weights,
            player_index=offdef_player_index,
            prior=offdef_prior,
            lambdas=offdef_lambdas,
        )
        raw_offense, raw_defense = _offdef_arrays_for_total_index(classic_offdef.coefficients, offdef_player_index, player_index)
        offense, defense = _offdef_arrays_for_total_index(xrapm_offdef.coefficients, offdef_player_index, player_index)
        xrapm_total = offense + defense
        split_method = "joint_offdef_possession"
    else:
        raw_offense = classic.coefficients / 2.0
        raw_defense = classic.coefficients - raw_offense
        offense = stint_xrapm.coefficients / 2.0
        defense = stint_xrapm.coefficients - offense
        xrapm_total = stint_xrapm.coefficients
        split_method = "total_halves_fallback"

    rows = coefficients_to_player_rows(
        season=target_season,
        player_index=player_index,
        total=xrapm_total,
        offense=offense,
        defense=defense,
        raw_total=classic.coefficients,
        raw_offense=raw_offense,
        raw_defense=raw_defense,
        prior_total=prior,
        uncertainty_total=uncertainty,
        minutes_by_player=minutes_by_player,
        possessions_by_player=possessions_by_player,
        as_of_date=as_of_date,
    )
    if output_player_ids:
        rows = rows[rows["player_id"].astype(int).isin(output_player_ids)].copy()
    rows["scoring_version"] = SCORING_VERSION
    rows["snapshot_type"] = "rolling_asof"
    rows["training_stints"] = int(x.shape[0])
    rows["training_offdef_possessions"] = int(offdef_x.shape[0])
    rows["training_possessions"] = float(np.asarray(weights, dtype=float).sum())
    rows["lambda"] = float(lambda_value)
    rows["split_method"] = split_method

    metadata = {
        "season": target_season,
        "as_of_date": as_of_date,
        "available": True,
        "player_count": int(len(rows)),
        "training_stints": int(x.shape[0]),
        "training_offdef_possessions": int(offdef_x.shape[0]),
        "training_possessions": float(np.asarray(weights, dtype=float).sum()),
        "prior_model": prior_metadata,
        "lambda": float(lambda_value),
        "split_method": split_method,
    }
    return rows.reset_index(drop=True), metadata


def build_rolling_xrapm(
    *,
    target_season: str,
    repo_dir: Path,
    phase: str = "regular",
    output_root: Optional[str] = None,
    as_of_date: str = "",
    snapshot_frequency: str = "weekly",
    max_snapshots: Optional[int] = None,
    lambda_value: float = DEFAULT_BASE_LAMBDA,
    overwrite: bool = False,
) -> int:
    games = _read_intermediate(repo_dir, "games", target_season, phase=phase, output_root=output_root)
    snapshot_dates = _snapshot_dates_for_season(
        games,
        as_of_date=as_of_date,
        snapshot_frequency=snapshot_frequency,
        max_snapshots=max_snapshots,
    )
    if not snapshot_dates:
        print(f"[xrapm] No rolling snapshot dates for {target_season}")
        return 1

    frames: list[pd.DataFrame] = []
    metadata_rows: list[dict[str, Any]] = []
    for idx, snapshot_date in enumerate(snapshot_dates, start=1):
        print(f"[xrapm-rolling] Fitting {target_season} as_of={snapshot_date} ({idx}/{len(snapshot_dates)})")
        rows, metadata = _fit_rolling_snapshot(
            target_season=target_season,
            as_of_date=snapshot_date,
            repo_dir=repo_dir,
            phase=phase,
            output_root=output_root,
            lambda_value=lambda_value,
        )
        metadata_rows.append(metadata)
        if not rows.empty:
            frames.append(rows)

    output = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    output_path = rolling_outputs_path(repo_dir, output_root_override=output_root)
    if output_path.exists() and not overwrite:
        existing = pd.read_parquet(output_path)
        remove_dates = set(snapshot_dates)
        keep = ~(
            existing["season"].astype(str).eq(target_season)
            & existing["as_of_date"].astype(str).isin(remove_dates)
        )
        output = pd.concat([existing[keep].copy(), output], ignore_index=True, sort=False)
    ensure_parent(output_path)
    output.to_parquet(output_path, index=False, compression="zstd")
    summary = {
        "season": target_season,
        "phase": phase,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_frequency": snapshot_frequency,
        "requested_as_of_date": as_of_date,
        "snapshot_dates": snapshot_dates,
        "row_count": int(len(output)),
        "snapshots": metadata_rows,
    }
    write_json(report_path(repo_dir, f"rolling_snapshot_summary_{target_season}.json", output_root_override=output_root), summary)
    print(f"[xrapm] Wrote rolling snapshots {output_path} rows={len(output)}")
    return 0 if frames else 1


def _team_strength_from_minutes(minutes: pd.DataFrame, ratings: dict[int, float]) -> tuple[float, float, int]:
    if minutes.empty:
        return 0.0, 0.0, 0
    by_player = minutes.groupby("player_id", as_index=False)["minutes"].sum()
    total_minutes = float(by_player["minutes"].sum())
    if total_minutes <= 0:
        return 0.0, 0.0, 0
    strength = 0.0
    covered_minutes = 0.0
    covered_players = 0
    for _, row in by_player.iterrows():
        player_id = int(row["player_id"])
        rating = ratings.get(player_id)
        if rating is None:
            continue
        player_minutes = float(row["minutes"])
        projected_minutes = (player_minutes / total_minutes) * 240.0
        strength += float(rating) * (projected_minutes / 48.0)
        covered_minutes += player_minutes
        covered_players += 1
    return strength, covered_minutes / total_minutes, covered_players


def _game_prediction_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    if predictions.empty:
        return {
            "games": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "correlation": float("nan"),
            "winner_accuracy": float("nan"),
        }
    actual = predictions["actual_margin"].to_numpy(dtype=float)
    predicted = predictions["predicted_margin"].to_numpy(dtype=float)
    error = predicted - actual
    corr = float(np.corrcoef(predicted, actual)[0, 1]) if len(predictions) > 1 and np.std(predicted) > 0 and np.std(actual) > 0 else float("nan")
    winner_accuracy = float((np.sign(predicted) == np.sign(actual)).mean())
    return {
        "games": int(len(predictions)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "correlation": corr,
        "winner_accuracy": winner_accuracy,
        "mean_error": float(np.mean(error)),
        "predicted_margin_std": float(np.std(predicted)),
        "actual_margin_std": float(np.std(actual)),
    }


def predict_rolling_xrapm_games(
    *,
    target_season: str,
    repo_dir: Path,
    phase: str = "regular",
    output_root: Optional[str] = None,
    min_prior_team_games: int = 3,
    home_court_points: float = 0.0,
    overwrite: bool = False,
) -> int:
    snapshots_path = rolling_outputs_path(repo_dir, output_root_override=output_root)
    if not snapshots_path.exists():
        print(f"[xrapm] Missing rolling snapshots: {snapshots_path}")
        return 1
    snapshots = pd.read_parquet(snapshots_path)
    snapshots = snapshots[snapshots["season"].astype(str).eq(target_season)].copy()
    if snapshots.empty:
        print(f"[xrapm] No rolling snapshots for {target_season}: {snapshots_path}")
        return 1
    if "scoring_version" not in snapshots or not snapshots.scoring_version.eq(SCORING_VERSION).all():
        raise ValueError("Stale rolling xRAPM snapshots; rebuild them before predicting games")
    snapshots["snapshot_date"] = pd.to_datetime(snapshots["as_of_date"], errors="coerce", format="mixed")
    snapshots = snapshots.dropna(subset=["snapshot_date"]).copy()
    snapshot_dates = sorted(snapshots["snapshot_date"].drop_duplicates().tolist())
    if not snapshot_dates:
        print(f"[xrapm] No usable rolling snapshot dates for {target_season}")
        return 1

    games = _read_intermediate(repo_dir, "games", target_season, phase=phase, output_root=output_root).copy()
    box_players = _read_intermediate(repo_dir, "box_player_game", target_season, phase=phase, output_root=output_root).copy()
    box_teams = _read_intermediate(repo_dir, "box_team_game", target_season, phase=phase, output_root=output_root).copy()
    games["game_date_dt"] = pd.to_datetime(games["game_date"], errors="coerce", format="mixed")
    box_players["game_date_dt"] = pd.to_datetime(box_players["game_date"], errors="coerce", format="mixed")
    box_teams["game_date_dt"] = pd.to_datetime(box_teams["game_date"], errors="coerce", format="mixed")

    team_points = box_teams.pivot_table(index="game_id", columns="team_id", values="points", aggfunc="first")
    team_possessions = box_teams.pivot_table(index="game_id", columns="team_id", values="possessions", aggfunc="first")
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for _, game in games.sort_values(["game_date_dt", "game_id"], kind="stable").iterrows():
        game_date = game["game_date_dt"]
        if pd.isna(game_date):
            skipped.append({"game_id": str(game["game_id"]), "reason": "missing_game_date"})
            continue
        available_dates = [date for date in snapshot_dates if date <= game_date]
        if not available_dates:
            skipped.append({"game_id": str(game["game_id"]), "reason": "no_prior_snapshot"})
            continue
        snapshot_date = available_dates[-1]
        snapshot = snapshots[snapshots["snapshot_date"].eq(snapshot_date)]
        ratings = {int(row["player_id"]): float(row["xRAPM"]) for _, row in snapshot.iterrows()}

        game_id = str(game["game_id"])
        home_team_id = int(game["home_team_id"])
        away_team_id = int(game["away_team_id"])
        prior_team_games = box_teams[box_teams["game_date_dt"] < game_date].groupby("team_id")["game_id"].nunique()
        home_prior_games = int(prior_team_games.get(home_team_id, 0))
        away_prior_games = int(prior_team_games.get(away_team_id, 0))
        if home_prior_games < min_prior_team_games or away_prior_games < min_prior_team_games:
            skipped.append({"game_id": game_id, "reason": "insufficient_prior_team_games"})
            continue

        prior_players = box_players[box_players["game_date_dt"] < game_date]
        home_minutes = prior_players[prior_players["team_id"].astype(int).eq(home_team_id)]
        away_minutes = prior_players[prior_players["team_id"].astype(int).eq(away_team_id)]
        home_strength, home_minutes_coverage, home_players_covered = _team_strength_from_minutes(home_minutes, ratings)
        away_strength, away_minutes_coverage, away_players_covered = _team_strength_from_minutes(away_minutes, ratings)
        if home_minutes_coverage <= 0 or away_minutes_coverage <= 0:
            skipped.append({"game_id": game_id, "reason": "missing_rating_coverage"})
            continue

        prior_team_poss = box_teams[(box_teams["game_date_dt"] < game_date) & box_teams["possessions"].notna()]
        home_prior_poss = prior_team_poss[prior_team_poss["team_id"].astype(int).eq(home_team_id)]["possessions"]
        away_prior_poss = prior_team_poss[prior_team_poss["team_id"].astype(int).eq(away_team_id)]["possessions"]
        league_prior_poss = prior_team_poss["possessions"]
        if not home_prior_poss.empty and not away_prior_poss.empty:
            projected_possessions = float((home_prior_poss.mean() + away_prior_poss.mean()) / 2.0)
        elif not league_prior_poss.empty:
            projected_possessions = float(league_prior_poss.mean())
        else:
            projected_possessions = 100.0

        if game_id not in team_points.index or home_team_id not in team_points.columns or away_team_id not in team_points.columns:
            skipped.append({"game_id": game_id, "reason": "missing_actual_points"})
            continue
        actual_home_points = float(team_points.at[game_id, home_team_id])
        actual_away_points = float(team_points.at[game_id, away_team_id])
        if not np.isfinite(actual_home_points) or not np.isfinite(actual_away_points):
            skipped.append({"game_id": game_id, "reason": "missing_actual_points"})
            continue

        actual_possessions = float("nan")
        if game_id in team_possessions.index and home_team_id in team_possessions.columns and away_team_id in team_possessions.columns:
            actual_possessions = float(np.nanmean([team_possessions.at[game_id, home_team_id], team_possessions.at[game_id, away_team_id]]))

        predicted_margin = ((home_strength - away_strength) * projected_possessions / 100.0) + float(home_court_points)
        actual_margin = actual_home_points - actual_away_points
        rows.append(
            {
                "season": target_season,
                "game_id": game_id,
                "game_date": pd.Timestamp(game_date).strftime("%Y-%m-%d"),
                "snapshot_as_of_date": pd.Timestamp(snapshot_date).strftime("%Y-%m-%d"),
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "home_team": game.get("home_team", ""),
                "away_team": game.get("away_team", ""),
                "home_strength_per100": float(home_strength),
                "away_strength_per100": float(away_strength),
                "strength_diff_per100": float(home_strength - away_strength),
                "projected_possessions": projected_possessions,
                "home_court_points": float(home_court_points),
                "predicted_margin": float(predicted_margin),
                "actual_margin": float(actual_margin),
                "prediction_error": float(predicted_margin - actual_margin),
                "actual_home_points": actual_home_points,
                "actual_away_points": actual_away_points,
                "actual_possessions": actual_possessions,
                "home_prior_games": home_prior_games,
                "away_prior_games": away_prior_games,
                "home_minutes_coverage": float(home_minutes_coverage),
                "away_minutes_coverage": float(away_minutes_coverage),
                "home_players_covered": int(home_players_covered),
                "away_players_covered": int(away_players_covered),
            }
        )

    predictions = pd.DataFrame(rows)
    metrics = _game_prediction_metrics(predictions)
    output_path = game_predictions_path(repo_dir, target_season, output_root_override=output_root)
    if output_path.exists() and not overwrite:
        print(f"[xrapm] Game predictions already exist (use --overwrite): {output_path}")
        return 0
    ensure_parent(output_path)
    predictions.to_parquet(output_path, index=False, compression="zstd")
    write_json(
        report_path(repo_dir, f"game_prediction_summary_{target_season}.json", output_root_override=output_root),
        {
            "season": target_season,
            "phase": phase,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "min_prior_team_games": int(min_prior_team_games),
            "home_court_points": float(home_court_points),
            "snapshot_count": int(len(snapshot_dates)),
            "prediction_rows": int(len(predictions)),
            "metrics": metrics,
            "skipped_count": int(len(skipped)),
            "skipped": skipped[:500],
            "method": (
                "Pregame-style prediction using latest rolling xRAPM snapshot on or before game date, "
                "season-to-date team minutes as projected rotation, and prior team possessions as projected pace."
            ),
        },
    )
    print(f"[xrapm] Wrote game predictions {output_path} rows={len(predictions)}")
    print(f"[xrapm] Game prediction metrics: {metrics}")
    return 0 if not predictions.empty else 1


def validate_xrapm(
    *,
    start_season: str,
    end_season: str,
    repo_dir: Path,
    phase: str = "regular",
    output_root: Optional[str] = None,
    lambda_value: float = DEFAULT_BASE_LAMBDA,
    overwrite: bool = False,
) -> int:
    all_seasons = [season for season in get_available_seasons() if start_season <= season <= end_season]
    comparison_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for season in all_seasons:
        try:
            target_stints = _read_intermediate(repo_dir, "stints", season, phase=phase, output_root=output_root)
        except FileNotFoundError:
            skipped.append({"season": season, "reason": "missing_target_stints"})
            continue
        train_frames: list[pd.DataFrame] = []
        for train_season in get_available_seasons():
            if train_season >= season:
                break
            try:
                train_frame = _read_intermediate(repo_dir, "stints", train_season, phase=phase, output_root=output_root)
            except FileNotFoundError:
                continue
            if not train_frame.empty:
                train_frames.append(train_frame)
        if not train_frames:
            skipped.append({"season": season, "reason": "missing_prior_training_stints"})
            continue

        train_stints = pd.concat(train_frames, ignore_index=True, sort=False)
        train_x, train_y, train_weights, train_player_index = build_total_rapm_matrix(train_stints)
        target_x, target_y, target_weights, _ = build_total_rapm_matrix(target_stints, train_player_index)
        if train_x.shape[0] == 0 or target_x.shape[0] == 0:
            skipped.append({"season": season, "reason": "empty_design_matrix"})
            continue
        classic = fit_classic_rapm(
            train_x,
            train_y,
            weights=train_weights,
            player_index=train_player_index,
            lambda_value=lambda_value,
        )
        prev_baseline_coefficients = np.zeros(train_x.shape[1], dtype=float)
        prev_season = _previous_season(season)
        if prev_season is not None:
            try:
                prev_stints = _read_intermediate(repo_dir, "stints", prev_season, phase=phase, output_root=output_root)
                prev_x, prev_y, prev_weights, _ = build_total_rapm_matrix(prev_stints, train_player_index)
                if prev_x.shape[0] > 0:
                    prev_baseline_coefficients = fit_classic_rapm(
                        prev_x,
                        prev_y,
                        weights=prev_weights,
                        player_index=train_player_index,
                        lambda_value=lambda_value,
                    ).coefficients
            except FileNotFoundError:
                prev_baseline_coefficients = np.zeros(train_x.shape[1], dtype=float)
        prior_model, _prior_metadata = _fit_box_prior_from_training(
            repo_dir,
            [train_season for train_season in get_available_seasons() if train_season < season],
            phase=phase,
            output_root=output_root,
            lambda_value=lambda_value,
        )
        prior_features = pd.DataFrame()
        if prev_season is not None and prior_model is not None:
            try:
                prior_features = _feature_rows_for_season(repo_dir, prev_season, phase=phase, output_root=output_root)
            except FileNotFoundError:
                prior_features = pd.DataFrame()
        prior = _predict_prior_for_player_index(prior_model, prior_features, train_player_index)
        xrapm = fit_prior_centered_xrapm(
            train_x,
            train_y,
            weights=train_weights,
            player_index=train_player_index,
            prior=prior,
            lambdas=lambda_value,
        )
        predictions = {
            "previous_season_baseline": target_x @ prev_baseline_coefficients,
            "box_only_prior": target_x @ prior,
            "classic_rapm": target_x @ classic.coefficients,
            "xrapm": target_x @ xrapm.coefficients,
        }
        for model, predicted_values in predictions.items():
            for actual_value, predicted_value, weight in zip(target_y, np.asarray(predicted_values).ravel(), target_weights):
                comparison_rows.append(
                    {
                        "season": season,
                        "model": model,
                        "actual": float(actual_value),
                        "predicted": float(predicted_value),
                        "weight": float(weight) if float(weight) > 0 else 1.0,
                    }
                )

    metrics = compare_model_predictions(comparison_rows)
    accepted, reason = accepted_model(metrics, candidate="xrapm")
    metrics_path = report_path(repo_dir, "rolling_validation.csv", output_root_override=output_root)
    predictions_path = report_path(repo_dir, "rolling_predictions.parquet", output_root_override=output_root)
    if metrics_path.exists() and not overwrite:
        print(f"[xrapm] Validation report already exists (use --overwrite): {metrics_path}")
        return 0
    ensure_parent(metrics_path)
    metrics.to_csv(metrics_path, index=False)
    predictions_df = pd.DataFrame(comparison_rows)
    ensure_parent(predictions_path)
    predictions_df.to_parquet(predictions_path, index=False, compression="zstd")
    avg_weighted_rmse = (
        metrics.groupby("model")["weighted_rmse"].mean().sort_values().to_dict()
        if not metrics.empty
        else {}
    )
    season_count = int(metrics["season"].nunique()) if not metrics.empty else 0
    write_json(
        report_path(repo_dir, "model_selection.json", output_root_override=output_root),
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "accepted": bool(accepted),
            "reason": reason,
            "validation_rows": int(len(comparison_rows)),
            "validation_seasons": season_count,
            "average_weighted_rmse": {str(k): float(v) for k, v in avg_weighted_rmse.items()},
            "lambda": float(lambda_value),
            "skipped": skipped,
            "rule": (
                "Accept xRAPM only when walk-forward validation beats simpler baselines; "
                "missing target/training intermediates are skipped and recorded."
            ),
        },
    )
    print(f"[xrapm] Wrote validation report {metrics_path}")
    print(f"[xrapm] Wrote validation predictions {predictions_path}")
    print(f"[xrapm] Model selection: accepted={accepted} reason={reason}")
    return 0


def export_xrapm(
    *,
    season: str,
    repo_dir: Path,
    output_root: Optional[str] = None,
    as_of_date: str = "",
    overwrite: bool = False,
) -> int:
    artifact = artifact_path(repo_dir, "xrapm_model", season, output_root_override=output_root)
    if not artifact.exists():
        print(f"[xrapm] Missing model artifact: {artifact}")
        return 1
    with artifact.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("scoring_version") != SCORING_VERSION:
        raise ValueError("Stale xRAPM model; rebuild base and retrain before export")
    coeffs = {int(pid): float(value) for pid, value in payload.get("xrapm_coefficients", {}).items()}
    player_index = {pid: idx for idx, pid in enumerate(sorted(coeffs))}
    ordered_players = sorted(coeffs)
    total = np.asarray([coeffs[pid] for pid in ordered_players], dtype=float)
    prior_payload = {int(pid): float(value) for pid, value in payload.get("prior_coefficients", {}).items()}
    offense_payload = {int(pid): float(value) for pid, value in payload.get("xrapm_offense_coefficients", {}).items()}
    defense_payload = {int(pid): float(value) for pid, value in payload.get("xrapm_defense_coefficients", {}).items()}
    raw_payload = {int(pid): float(value) for pid, value in payload.get("classic_coefficients", {}).items()}
    raw_offense_payload = {int(pid): float(value) for pid, value in payload.get("classic_offense_coefficients", {}).items()}
    raw_defense_payload = {int(pid): float(value) for pid, value in payload.get("classic_defense_coefficients", {}).items()}
    uncertainty_payload = {int(pid): float(value) for pid, value in payload.get("uncertainty_rapm", {}).items()}
    prior = np.asarray([prior_payload.get(pid, 0.0) for pid in ordered_players], dtype=float)
    offense = np.asarray([offense_payload.get(pid, total[idx] / 2.0) for idx, pid in enumerate(ordered_players)], dtype=float)
    defense = np.asarray([defense_payload.get(pid, total[idx] - offense[idx]) for idx, pid in enumerate(ordered_players)], dtype=float)
    raw = np.asarray([raw_payload.get(pid, total[idx]) for idx, pid in enumerate(ordered_players)], dtype=float)
    raw_offense = np.asarray([raw_offense_payload.get(pid, raw[idx] / 2.0) for idx, pid in enumerate(ordered_players)], dtype=float)
    raw_defense = np.asarray([raw_defense_payload.get(pid, raw[idx] - raw_offense[idx]) for idx, pid in enumerate(ordered_players)], dtype=float)
    uncertainty = np.asarray([uncertainty_payload.get(pid, np.nan) for pid in ordered_players], dtype=float)
    rows = coefficients_to_player_rows(
        season=season,
        player_index=player_index,
        total=total,
        offense=offense,
        defense=defense,
        raw_total=raw,
        raw_offense=raw_offense,
        raw_defense=raw_defense,
        prior_total=prior,
        uncertainty_total=uncertainty,
        as_of_date=as_of_date,
    )
    output_path = player_outputs_path(repo_dir, output_root_override=output_root)
    if output_path.exists() and not overwrite:
        existing = pd.read_parquet(output_path)
        existing = existing[~((existing["season"].astype(str).eq(season)) & (existing["as_of_date"].fillna("").astype(str).eq(as_of_date)))].copy()
        rows = pd.concat([existing, rows], ignore_index=True, sort=False)
    ensure_parent(output_path)
    rows.to_parquet(output_path, index=False, compression="zstd")
    print(f"[xrapm] Exported {output_path} rows={len(rows)}")
    return 0
