#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.request import Request, urlopen

import pandas as pd
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.admin.download_player_bios import (  # type: ignore
    PLAYER_BIO_COLUMNS,
    _parse_height_inches,
    _parse_weight_lbs,
    _safe_str,
)
from backend.config import (  # type: ignore
    DEFAULT_NBA_DATA_REPO_DIR,
    build_player_bios_filename,
    get_canonical_data_file_path,
)


BBR_BASE_URL = "https://www.basketball-reference.com"
BBR_LETTERS = "abcdefghijklmnopqrstuvwxyz"
REQUEST_PAUSE_SECONDS = 2.0


def _normalize_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", _safe_str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = text.replace(".", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    pieces = [piece for piece in text.split() if piece not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(pieces)


def _season_start(value: Any) -> Optional[int]:
    text = _safe_str(value)
    match = re.match(r"^(\d{4})-\d{2}$", text)
    if match:
        return int(match.group(1))
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except Exception:
        return None


def _to_int(value: Any) -> Optional[int]:
    try:
        if pd.isna(value):
            return None
        text = str(value).strip()
        if not text:
            return None
        return int(float(text))
    except Exception:
        return None


def _normalize_birthdate(value: Any) -> str:
    text = _safe_str(value)
    if not text:
        return ""
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return ""
    return parsed.strftime("%Y-%m-%dT00:00:00")


def _fetch_bbr_player_index_letter(letter: str, timeout: float) -> str:
    url = f"{BBR_BASE_URL}/players/{letter}/"
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; GLA player biodata backfill)",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _parse_bbr_player_index_html(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="players")
    if table is None or table.tbody is None:
        return []

    records: list[dict[str, Any]] = []
    for tr in table.tbody.find_all("tr"):
        if "thead" in tr.get("class", []):
            continue
        row: dict[str, Any] = {}
        for cell in tr.find_all(["th", "td"]):
            key = cell.get("data-stat")
            if not key:
                continue
            row[key] = cell.get_text(strip=True)
            if key == "player":
                link = cell.find("a")
                if link is not None:
                    row["bbr_url"] = f"{BBR_BASE_URL}{link.get('href')}"
                    row["bbr_id"] = Path(str(link.get("href"))).stem
        player = _safe_str(row.get("player"))
        if player:
            records.append(
                {
                    "bbr_player": player,
                    "bbr_name_key": _normalize_name(player),
                    "bbr_from_year": _to_int(row.get("year_min")),
                    "bbr_to_year": _to_int(row.get("year_max")),
                    "bbr_position": _safe_str(row.get("pos")),
                    "bbr_height": _safe_str(row.get("height")),
                    "bbr_height_inches": _parse_height_inches(row.get("height")),
                    "bbr_weight_lbs": _parse_weight_lbs(row.get("weight")),
                    "bbr_birthdate": _normalize_birthdate(row.get("birth_date")),
                    "bbr_colleges": _safe_str(row.get("colleges")),
                    "bbr_id": _safe_str(row.get("bbr_id")),
                    "bbr_url": _safe_str(row.get("bbr_url")),
                }
            )
    return records


def fetch_bbr_player_index(
    *,
    letters: str = BBR_LETTERS,
    timeout: float = 20.0,
    pause_seconds: float = REQUEST_PAUSE_SECONDS,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for index, letter in enumerate(letters, start=1):
        print(f"[basketball_reference] fetching {letter} ({index}/{len(letters)})")
        html = _fetch_bbr_player_index_letter(letter, timeout=timeout)
        records.extend(_parse_bbr_player_index_html(html))
        if index < len(letters):
            time.sleep(pause_seconds)
    return pd.DataFrame(records)


def _candidate_name(row: pd.Series) -> str:
    display = _safe_str(row.get("display_first_last"))
    if display:
        return display
    return f"{_safe_str(row.get('first_name'))} {_safe_str(row.get('last_name'))}".strip()


def _score_candidate(row: pd.Series, candidate: pd.Series) -> int:
    score = 0
    row_name = _normalize_name(_candidate_name(row))
    row_parts = row_name.split()
    candidate_name = _safe_str(candidate.get("bbr_name_key"))
    candidate_parts = candidate_name.split()
    row_birthdate = _normalize_birthdate(row.get("birthdate"))
    candidate_birthdate = _safe_str(candidate.get("bbr_birthdate"))
    if row_birthdate and candidate_birthdate and row_birthdate == candidate_birthdate:
        score += 20
    if row_parts and candidate_parts and row_parts[-1] == candidate_parts[-1]:
        score += 3
    if row_parts and candidate_parts and row_parts[0] == candidate_parts[0]:
        score += 2
    gla_first = _season_start(row.get("first_gla_season")) or _to_int(row.get("from_year"))
    gla_last = _season_start(row.get("last_gla_season")) or _to_int(row.get("to_year")) or gla_first
    bbr_first = _to_int(candidate.get("bbr_from_year"))
    bbr_last = _to_int(candidate.get("bbr_to_year")) or bbr_first
    if gla_first is not None and bbr_first is not None and bbr_last is not None:
        if bbr_first <= gla_first + 1 and bbr_last >= gla_first:
            score += 5
        if gla_last is not None and bbr_first <= gla_last + 1 and bbr_last >= gla_last:
            score += 3
        if gla_last is not None and bbr_first <= gla_last and bbr_last >= gla_first:
            score += 8
    if _safe_str(row.get("player_slug")) and _safe_str(candidate.get("bbr_id")):
        nba_slug = _safe_str(row.get("player_slug")).replace("-", "")
        bbr_id = _safe_str(candidate.get("bbr_id"))
        if nba_slug[:5] and nba_slug[:5] in bbr_id:
            score += 1
    return score


def _best_bbr_match(row: pd.Series, by_name: dict[str, pd.DataFrame]) -> Optional[pd.Series]:
    name = _candidate_name(row)
    key = _normalize_name(name)
    row_parts = key.split()
    candidates = by_name.get(key)
    if candidates is None and row_parts:
        row_birthdate = _normalize_birthdate(row.get("birthdate"))
        if not row_birthdate:
            return None
        last_name = row_parts[-1]
        fallback_groups = [
            group
            for name_key, group in by_name.items()
            if name_key.split() and name_key.split()[-1] == last_name
        ]
        if not fallback_groups:
            return None
        candidates = pd.concat(fallback_groups, ignore_index=False)
        birthday_matches = candidates[candidates["bbr_birthdate"].astype(str).eq(row_birthdate)]
        if birthday_matches.empty:
            return None
        candidates = birthday_matches
    if candidates is None or candidates.empty:
        return None
    if len(candidates) == 1:
        return candidates.iloc[0]

    scored = [(index, _score_candidate(row, candidate)) for index, candidate in candidates.iterrows()]
    scored.sort(key=lambda item: item[1], reverse=True)
    if not scored or scored[0][1] <= 0:
        return None
    if len(scored) > 1 and scored[0][1] == scored[1][1]:
        return None
    return candidates.loc[scored[0][0]]


def _append_source(existing: Any, source: str) -> str:
    parts = [part.strip() for part in _safe_str(existing).split(";") if part.strip()]
    if source not in parts:
        parts.append(source)
    return ";".join(parts)


def _has_value(value: Any) -> bool:
    return bool(_safe_str(value))


def backfill_player_bios_from_bbr(
    bios: pd.DataFrame,
    bbr_index: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    out = bios.copy()
    by_name = {name: group.copy() for name, group in bbr_index.groupby("bbr_name_key")}
    summary = {
        "candidate_rows": 0,
        "matched_rows": 0,
        "updated_rows": 0,
        "birthdates_filled": 0,
        "heights_filled": 0,
        "weights_filled": 0,
        "still_unmatched": 0,
    }

    for index, row in out.iterrows():
        needs_birthdate = not _has_value(row.get("birthdate"))
        needs_height = pd.isna(row.get("height_inches")) or not _has_value(row.get("height"))
        needs_weight = pd.isna(row.get("weight_lbs"))
        if not (needs_birthdate or needs_height or needs_weight):
            continue

        summary["candidate_rows"] += 1
        match = _best_bbr_match(row, by_name)
        if match is None:
            summary["still_unmatched"] += 1
            continue
        summary["matched_rows"] += 1

        updated = False
        if needs_birthdate and _has_value(match.get("bbr_birthdate")):
            out.at[index, "birthdate"] = match["bbr_birthdate"]
            summary["birthdates_filled"] += 1
            updated = True
        if needs_height and _has_value(match.get("bbr_height")):
            out.at[index, "height"] = match["bbr_height"]
            out.at[index, "height_inches"] = match["bbr_height_inches"]
            summary["heights_filled"] += 1
            updated = True
        if needs_weight and not pd.isna(match.get("bbr_weight_lbs")):
            out.at[index, "weight_lbs"] = match["bbr_weight_lbs"]
            summary["weights_filled"] += 1
            updated = True
        if updated:
            summary["updated_rows"] += 1
            out.at[index, "source"] = _append_source(row.get("source"), "basketball_reference")
            has_birthdate = _has_value(out.at[index, "birthdate"])
            has_height = not pd.isna(out.at[index, "height_inches"])
            has_weight = not pd.isna(out.at[index, "weight_lbs"])
            if has_birthdate and has_height and has_weight:
                out.at[index, "fetch_status"] = "ok"
                out.at[index, "error"] = ""
            elif _safe_str(row.get("fetch_status")) != "ok":
                out.at[index, "fetch_status"] = "partial"
            out.at[index, "fetched_at"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

    for column in PLAYER_BIO_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[PLAYER_BIO_COLUMNS].copy()
    out["person_id"] = pd.to_numeric(out["person_id"], errors="coerce").astype("Int64")
    out = out[out["person_id"].notna()].copy()
    out["person_id"] = out["person_id"].astype(int)
    for column in ["height_inches", "weight_lbs", "from_year", "to_year", "gla_appearance_rows"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("Int64")
    out = out.sort_values("person_id", kind="stable").reset_index(drop=True)
    return out, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backfill missing player biodata from Basketball-Reference player index pages."
    )
    parser.add_argument(
        "--repo-dir",
        default=str(DEFAULT_NBA_DATA_REPO_DIR),
        help=f"NBA_Data repo root (default: {DEFAULT_NBA_DATA_REPO_DIR})",
    )
    parser.add_argument("--letters", default=BBR_LETTERS, help="Basketball-Reference index letters to fetch.")
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--pause-seconds", type=float, default=REQUEST_PAUSE_SECONDS)
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing the CSV.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    path = get_canonical_data_file_path(build_player_bios_filename(), repo_dir=repo_dir)
    if not path.exists():
        raise FileNotFoundError(f"Missing player bios CSV: {path}")

    bios = pd.read_csv(path)
    bbr_index = fetch_bbr_player_index(
        letters=args.letters,
        timeout=args.timeout_seconds,
        pause_seconds=args.pause_seconds,
    )
    updated, summary = backfill_player_bios_from_bbr(bios, bbr_index)
    print("[basketball_reference] summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    if not args.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        updated.to_csv(path, index=False)
        print(f"[basketball_reference] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
