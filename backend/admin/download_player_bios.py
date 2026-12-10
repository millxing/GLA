#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.config import (  # type: ignore
    DEFAULT_NBA_DATA_REPO_DIR,
    build_player_bios_filename,
    get_canonical_data_file_path,
    iter_data_family_files,
)


PLAYER_BIO_COLUMNS = [
    "person_id",
    "display_first_last",
    "first_name",
    "last_name",
    "player_slug",
    "birthdate",
    "height",
    "height_inches",
    "weight_lbs",
    "position",
    "school",
    "country",
    "from_year",
    "to_year",
    "first_gla_season",
    "last_gla_season",
    "gla_seasons",
    "gla_appearance_rows",
    "source",
    "fetch_status",
    "error",
    "fetched_at",
]

API_TIMEOUT_SECONDS = 30.0
REQUEST_RETRIES = 3
REQUEST_PAUSE_SECONDS = 0.75
SAVE_EVERY_PLAYERS = 25


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _season_sort_key(season: str) -> int:
    match = re.match(r"^(\d{4})-\d{2}$", str(season))
    if not match:
        return 9999
    return int(match.group(1))


def _season_from_players_path(path: Path) -> Optional[str]:
    match = re.search(r"box_score_traditional_v3_players_(\d{4}-\d{2})\.csv$", path.name)
    return match.group(1) if match else None


def _safe_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _to_int_or_none(value: Any) -> Optional[int]:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except Exception:
        return None


def _normalize_person_id(value: Any) -> Optional[int]:
    person_id = _to_int_or_none(value)
    if person_id is None or person_id <= 0:
        return None
    return person_id


def _parse_height_inches(value: Any) -> Optional[int]:
    text = _safe_str(value)
    if not text:
        return None

    feet_inches = re.match(r"^\s*(\d+)\s*[-']\s*(\d+)", text)
    if feet_inches:
        return int(feet_inches.group(1)) * 12 + int(feet_inches.group(2))

    inches = re.match(r"^\s*(\d+)\s*(?:in|inches)?\s*$", text, flags=re.IGNORECASE)
    if inches:
        return int(inches.group(1))

    return None


def _parse_weight_lbs(value: Any) -> Optional[int]:
    text = _safe_str(value)
    if not text:
        return None
    match = re.search(r"\d+", text)
    if not match:
        return None
    return int(match.group(0))


def _is_non_retriable_missing_response(error: Exception) -> bool:
    return isinstance(error, KeyError) and str(error).strip("\"'") == "resultSet"


def _coerce_output_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in PLAYER_BIO_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[PLAYER_BIO_COLUMNS].copy()
    if not out.empty:
        out["person_id"] = pd.to_numeric(out["person_id"], errors="coerce").astype("Int64")
        out = out[out["person_id"].notna()].copy()
        out["person_id"] = out["person_id"].astype(int)
        for column in ["height_inches", "weight_lbs", "from_year", "to_year", "gla_appearance_rows"]:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("Int64")
        out = out.drop_duplicates(subset=["person_id"], keep="last")
        out = out.sort_values(["person_id"], kind="stable").reset_index(drop=True)
    return out


def _read_existing_output(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=PLAYER_BIO_COLUMNS)
    return _coerce_output_frame(pd.read_csv(path))


def _write_output(path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    out = _coerce_output_frame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def _first_nonempty(series: pd.Series) -> str:
    for value in series:
        text = _safe_str(value)
        if text:
            return text
    return ""


def build_player_universe(repo_dir: Path) -> pd.DataFrame:
    paths = iter_data_family_files(
        repo_dir,
        "box_score_traditional",
        pattern="box_score_traditional_v3_players_*.csv",
    )
    frames: list[pd.DataFrame] = []
    for path in paths:
        season = _season_from_players_path(path)
        if not season:
            continue
        df = pd.read_csv(
            path,
            dtype={"person_id": "string"},
            usecols=lambda column: column
            in {"person_id", "first_name", "family_name", "name_i", "player_slug"},
        )
        if df.empty:
            continue
        df["person_id"] = df["person_id"].map(_normalize_person_id)
        df = df[df["person_id"].notna()].copy()
        if df.empty:
            continue
        df["person_id"] = df["person_id"].astype(int)
        df["season"] = season
        frames.append(df)

    if not frames:
        return pd.DataFrame(
            columns=[
                "person_id",
                "display_first_last",
                "first_name",
                "last_name",
                "player_slug",
                "first_gla_season",
                "last_gla_season",
                "gla_seasons",
                "gla_appearance_rows",
            ]
        )

    all_rows = pd.concat(frames, ignore_index=True, sort=False)
    grouped_rows: list[dict[str, Any]] = []
    for person_id, group in all_rows.groupby("person_id", sort=True):
        seasons = sorted({_safe_str(value) for value in group["season"] if _safe_str(value)}, key=_season_sort_key)
        first_name = _first_nonempty(group.get("first_name", pd.Series(dtype=object)))
        last_name = _first_nonempty(group.get("family_name", pd.Series(dtype=object)))
        name_i = _first_nonempty(group.get("name_i", pd.Series(dtype=object)))
        display_name = f"{first_name} {last_name}".strip() or name_i
        grouped_rows.append(
            {
                "person_id": int(person_id),
                "display_first_last": display_name,
                "first_name": first_name,
                "last_name": last_name,
                "player_slug": _first_nonempty(group.get("player_slug", pd.Series(dtype=object))),
                "first_gla_season": seasons[0] if seasons else "",
                "last_gla_season": seasons[-1] if seasons else "",
                "gla_seasons": "|".join(seasons),
                "gla_appearance_rows": int(len(group)),
            }
        )
    return pd.DataFrame(grouped_rows).sort_values(["person_id"], kind="stable").reset_index(drop=True)


def _extract_common_info_frame(response: Any) -> pd.DataFrame:
    if hasattr(response, "common_player_info"):
        return response.common_player_info.get_data_frame()
    data_frames = response.get_data_frames()
    if not data_frames:
        return pd.DataFrame()
    return data_frames[0]


def _fetch_common_player_info(person_id: int, timeout_seconds: float) -> pd.DataFrame:
    from nba_api.stats.endpoints import commonplayerinfo

    response = commonplayerinfo.CommonPlayerInfo(player_id=int(person_id), timeout=timeout_seconds)
    return _extract_common_info_frame(response)


def fetch_player_bio_row(
    universe_row: pd.Series,
    *,
    timeout_seconds: float,
    retries: int,
    fetcher: Optional[Callable[[int, float], pd.DataFrame]] = None,
) -> dict[str, Any]:
    person_id = int(universe_row["person_id"])
    fetch = fetcher or _fetch_common_player_info
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            info = fetch(person_id, timeout_seconds)
            if info.empty:
                raise RuntimeError("CommonPlayerInfo returned no rows")
            row = info.iloc[0]
            height = _safe_str(row.get("HEIGHT"))
            return {
                "person_id": person_id,
                "display_first_last": _safe_str(row.get("DISPLAY_FIRST_LAST"))
                or _safe_str(universe_row.get("display_first_last"))
                or f"{_safe_str(universe_row.get('first_name'))} {_safe_str(universe_row.get('last_name'))}".strip(),
                "first_name": _safe_str(row.get("FIRST_NAME")) or _safe_str(universe_row.get("first_name")),
                "last_name": _safe_str(row.get("LAST_NAME")) or _safe_str(universe_row.get("last_name")),
                "player_slug": _safe_str(row.get("PLAYER_SLUG")) or _safe_str(universe_row.get("player_slug")),
                "birthdate": _safe_str(row.get("BIRTHDATE")),
                "height": height,
                "height_inches": _parse_height_inches(height),
                "weight_lbs": _parse_weight_lbs(row.get("WEIGHT")),
                "position": _safe_str(row.get("POSITION")),
                "school": _safe_str(row.get("SCHOOL")),
                "country": _safe_str(row.get("COUNTRY")),
                "from_year": _to_int_or_none(row.get("FROM_YEAR")),
                "to_year": _to_int_or_none(row.get("TO_YEAR")),
                "first_gla_season": _safe_str(universe_row.get("first_gla_season")),
                "last_gla_season": _safe_str(universe_row.get("last_gla_season")),
                "gla_seasons": _safe_str(universe_row.get("gla_seasons")),
                "gla_appearance_rows": _to_int_or_none(universe_row.get("gla_appearance_rows")) or 0,
                "source": "commonplayerinfo",
                "fetch_status": "ok",
                "error": "",
                "fetched_at": _utc_now_iso(),
            }
        except Exception as exc:
            last_error = str(exc)
            if _is_non_retriable_missing_response(exc):
                break
            if attempt < retries:
                time.sleep(max(0.5, attempt))

    return {
        "person_id": person_id,
        "display_first_last": _safe_str(universe_row.get("display_first_last"))
        or f"{_safe_str(universe_row.get('first_name'))} {_safe_str(universe_row.get('last_name'))}".strip(),
        "first_name": _safe_str(universe_row.get("first_name")),
        "last_name": _safe_str(universe_row.get("last_name")),
        "player_slug": _safe_str(universe_row.get("player_slug")),
        "birthdate": "",
        "height": "",
        "height_inches": None,
        "weight_lbs": None,
        "position": "",
        "school": "",
        "country": "",
        "from_year": None,
        "to_year": None,
        "first_gla_season": _safe_str(universe_row.get("first_gla_season")),
        "last_gla_season": _safe_str(universe_row.get("last_gla_season")),
        "gla_seasons": _safe_str(universe_row.get("gla_seasons")),
        "gla_appearance_rows": _to_int_or_none(universe_row.get("gla_appearance_rows")) or 0,
        "source": "commonplayerinfo",
        "fetch_status": "error",
        "error": last_error,
        "fetched_at": _utc_now_iso(),
    }


def _merge_with_universe(existing: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return pd.DataFrame(columns=PLAYER_BIO_COLUMNS)

    merged = existing.drop(columns=[
        column for column in ["first_gla_season", "last_gla_season", "gla_seasons", "gla_appearance_rows"]
        if column in existing.columns
    ]).merge(
        universe[["person_id", "first_gla_season", "last_gla_season", "gla_seasons", "gla_appearance_rows"]],
        on="person_id",
        how="left",
    )
    return _coerce_output_frame(merged)


def download_player_bios(
    *,
    repo_dir: Path,
    force_refresh: bool,
    max_players: Optional[int],
    timeout_seconds: float,
    retries: int,
    pause_seconds: float,
    save_every: int,
    dry_run: bool,
    fetcher: Optional[Callable[[int, float], pd.DataFrame]] = None,
) -> int:
    output_path = get_canonical_data_file_path(build_player_bios_filename(), repo_dir=repo_dir)
    universe = build_player_universe(repo_dir)
    existing = _merge_with_universe(_read_existing_output(output_path), universe)
    ok_existing_ids = set(
        pd.to_numeric(
            existing.loc[existing["fetch_status"].astype(str).eq("ok"), "person_id"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .tolist()
    )

    if force_refresh:
        queue = universe.copy()
    else:
        queue = universe[~universe["person_id"].astype(int).isin(ok_existing_ids)].copy()
    if max_players is not None:
        queue = queue.head(max_players).copy()

    print(f"[player_bios] source players: {len(universe)}")
    print(f"[player_bios] existing ok rows: {len(ok_existing_ids)}")
    print(f"[player_bios] players to fetch: {len(queue)}")
    print(f"[player_bios] output: {output_path}")

    if dry_run:
        return 0

    if universe.empty:
        print("[player_bios] no player boxscore rows found")
        return 1

    rows_by_id: dict[int, dict[str, Any]] = {
        int(row["person_id"]): row.to_dict()
        for _, row in existing.iterrows()
        if not pd.isna(row.get("person_id"))
    }
    failures = 0
    failure_errors: list[str] = []

    if queue.empty:
        _write_output(output_path, pd.DataFrame(rows_by_id.values()))
        print("[player_bios] nothing to fetch")
        return 0

    for index, (_, universe_row) in enumerate(queue.iterrows(), start=1):
        person_id = int(universe_row["person_id"])
        print(f"  [{index}/{len(queue)}] {person_id}", end=" ", flush=True)
        row = fetch_player_bio_row(
            universe_row,
            timeout_seconds=timeout_seconds,
            retries=retries,
            fetcher=fetcher,
        )
        rows_by_id[person_id] = row
        if row["fetch_status"] == "ok":
            print(f"OK {row['display_first_last']}")
        else:
            failures += 1
            failure_errors.append(str(row["error"]))
            print(f"FAIL {row['error']}")

        if index % save_every == 0 or index == len(queue):
            print(f"  [save] writing progress through {index}/{len(queue)}")
            _write_output(output_path, pd.DataFrame(rows_by_id.values()))

        if index < len(queue):
            time.sleep(pause_seconds)

    print("[player_bios] complete")
    print(f"  rows: {len(rows_by_id)}")
    print(f"  failures: {failures}")
    if failures and any(error != "'resultSet'" for error in failure_errors):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download all-time player biodata for GLA players into NBA_Data/player_bios."
    )
    parser.add_argument(
        "--repo-dir",
        type=str,
        default=str(DEFAULT_NBA_DATA_REPO_DIR),
        help=f"NBA_Data repo root (default: {DEFAULT_NBA_DATA_REPO_DIR})",
    )
    parser.add_argument("--force-refresh", action="store_true", help="Refetch rows that already have fetch_status=ok.")
    parser.add_argument("--max-players", type=int, default=None, help="Optional cap on players fetched in this run.")
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=API_TIMEOUT_SECONDS,
        help=f"Per-request timeout in seconds (default: {API_TIMEOUT_SECONDS})",
    )
    parser.add_argument("--retries", type=int, default=REQUEST_RETRIES, help=f"Attempts per player (default: {REQUEST_RETRIES})")
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=REQUEST_PAUSE_SECONDS,
        help=f"Pause between player requests (default: {REQUEST_PAUSE_SECONDS})",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY_PLAYERS,
        help=f"Save progress every N fetched players (default: {SAVE_EVERY_PLAYERS})",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show planned work without hitting the API or writing output.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return download_player_bios(
        repo_dir=Path(args.repo_dir).expanduser().resolve(),
        force_refresh=args.force_refresh,
        max_players=args.max_players,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        pause_seconds=args.pause_seconds,
        save_every=args.save_every,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
