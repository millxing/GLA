#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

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


MANUAL_BIO_OVERRIDES = {
    2773: {"birthdate": "1981-04-18T00:00:00", "height": "6-4", "weight_lbs": 198, "source": "wikipedia"},
    201183: {"birthdate": "1983-11-16T00:00:00", "height": "6-5", "weight_lbs": 210, "source": "wikipedia"},
    201204: {"birthdate": "1985-03-14T00:00:00", "height": "6-8", "weight_lbs": 225, "source": "wikipedia"},
    203942: {"birthdate": "1992-02-01T00:00:00", "height": "6-10", "weight_lbs": 255, "source": "wikipedia"},
    204040: {"birthdate": "1991-08-05T00:00:00", "height": "6-8", "weight_lbs": 225, "source": "wikipedia"},
    1626218: {"birthdate": "1992-05-06T00:00:00", "height": "6-6", "weight_lbs": 192, "source": "wikipedia"},
    1628454: {"birthdate": "1994-09-05T00:00:00", "height": "6-8", "weight_lbs": 230, "source": "wikipedia"},
    1628473: {"birthdate": "1992-01-24T00:00:00", "height": "6-4", "weight_lbs": 220, "source": "wikipedia"},
    1629037: {"birthdate": "1996-08-23T00:00:00", "height": "6-3", "weight_lbs": 190, "source": "wikipedia"},
    1626260: {"height": "6-6", "weight_lbs": 210, "source": "wikipedia"},
    1629756: {"height": "6-8", "weight_lbs": 215, "source": "wikipedia"},
    1630607: {"height": "6-9", "weight_lbs": 215, "source": "wikipedia"},
    1641777: {"height": "6-11", "weight_lbs": 225, "source": "wikipedia"},
    1641811: {"height": "6-4", "weight_lbs": 180, "source": "wikipedia"},
    1642440: {"height": "6-7", "weight_lbs": 235, "source": "wikipedia"},
    1642486: {"height": "6-2", "weight_lbs": 180, "source": "wikipedia"},
}


def _append_source(existing: Any, source: str) -> str:
    parts = [part.strip() for part in _safe_str(existing).split(";") if part.strip()]
    if source not in parts:
        parts.append(source)
    return ";".join(parts)


def apply_manual_bio_overrides(
    bios: pd.DataFrame,
    overrides: dict[int, dict[str, Any]] = MANUAL_BIO_OVERRIDES,
) -> tuple[pd.DataFrame, dict[str, int]]:
    out = bios.copy()
    out["person_id"] = pd.to_numeric(out["person_id"], errors="coerce").astype("Int64")
    now = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    summary = {
        "override_ids": len(overrides),
        "matched_rows": 0,
        "updated_rows": 0,
        "birthdates_filled": 0,
        "heights_filled": 0,
        "weights_filled": 0,
    }

    for person_id, override in overrides.items():
        matches = out.index[out["person_id"].eq(int(person_id))].tolist()
        if not matches:
            continue
        index = matches[0]
        summary["matched_rows"] += 1
        updated = False

        birthdate = _safe_str(override.get("birthdate"))
        if birthdate and not _safe_str(out.at[index, "birthdate"]):
            out.at[index, "birthdate"] = birthdate
            summary["birthdates_filled"] += 1
            updated = True

        height = _safe_str(override.get("height"))
        if height and (pd.isna(out.at[index, "height_inches"]) or not _safe_str(out.at[index, "height"])):
            out.at[index, "height"] = height
            out.at[index, "height_inches"] = _parse_height_inches(height)
            summary["heights_filled"] += 1
            updated = True

        weight_lbs = _parse_weight_lbs(override.get("weight_lbs"))
        if weight_lbs is not None and pd.isna(out.at[index, "weight_lbs"]):
            out.at[index, "weight_lbs"] = weight_lbs
            summary["weights_filled"] += 1
            updated = True

        if updated:
            summary["updated_rows"] += 1
            out.at[index, "source"] = _append_source(out.at[index, "source"], _safe_str(override.get("source")) or "manual")
            out.at[index, "fetched_at"] = now
            if (
                _safe_str(out.at[index, "birthdate"])
                and not pd.isna(out.at[index, "height_inches"])
                and not pd.isna(out.at[index, "weight_lbs"])
            ):
                out.at[index, "fetch_status"] = "ok"
                out.at[index, "error"] = ""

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
    parser = argparse.ArgumentParser(description="Apply audited manual player biodata overrides.")
    parser.add_argument(
        "--repo-dir",
        default=str(DEFAULT_NBA_DATA_REPO_DIR),
        help=f"NBA_Data repo root (default: {DEFAULT_NBA_DATA_REPO_DIR})",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing the CSV.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    path = get_canonical_data_file_path(build_player_bios_filename(), repo_dir=repo_dir)
    if not path.exists():
        raise FileNotFoundError(f"Missing player bios CSV: {path}")
    bios = pd.read_csv(path)
    updated, summary = apply_manual_bio_overrides(bios)
    print("[manual_overrides] summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if not args.dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        updated.to_csv(path, index=False)
        print(f"[manual_overrides] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
