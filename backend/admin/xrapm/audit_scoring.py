"""Audit scoreboard-derived stint targets against independent official scores.

Run with the admin interpreter and PYTHONPATH=backend:
  python -m admin.xrapm.audit_scoring --input-root /path/to/xrapm --repo-dir /path/to/NBA_Data --report /path/to/report.json
This reads historical caches without treating them as valid training artifacts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .canonical import build_games
from .loaders import load_team_logs
from .stints import score_game_stints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--repo-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    results = []
    for file in sorted((args.input_root / 'intermediate/stints/regular').glob('*.parquet')):
        season = file.stem
        stints = pd.read_parquet(file)
        events = pd.read_parquet(args.input_root / f'intermediate/pbp_events/regular/{season}.parquet')
        box = pd.read_parquet(args.input_root / f'intermediate/box_team_game/regular/{season}.parquet')
        games = build_games(load_team_logs(args.repo_dir, season), season=season).set_index('game_id')
        event_groups = dict(tuple(events.groupby('game_id', sort=False)))
        box_groups = dict(tuple(box.groupby('game_id', sort=False)))
        comparisons = []
        for gid, frame in stints.groupby('game_id', sort=False):
            corrected = score_game_stints(frame, event_groups[gid], box_groups.get(gid))
            official = games.loc[gid]
            comparisons.append(dict(game_id=gid, home=int(corrected.points_home.sum()),
                                    away=int(corrected.points_away.sum()),
                                    official_home=int(official.official_points_home),
                                    official_away=int(official.official_points_away)))
        d = pd.DataFrame(comparisons)
        exact = d.home.eq(d.official_home) & d.away.eq(d.official_away)
        result = dict(season=season, games=len(d), exact_match_share=float(exact.mean()),
                      margin_correlation=float((d.home-d.away).corr(d.official_home-d.official_away)),
                      mismatches=d.loc[~exact].to_dict('records'))
        results.append(result)
        print(json.dumps(result), flush=True)
    if not results:
        raise ValueError('No cached seasons found')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2) + '\n')
    if any(r['exact_match_share'] < .996 or r['margin_correlation'] < .98 for r in results):
        raise SystemExit('Scoring audit failed; inspect mismatched games in the report')


if __name__ == '__main__':
    main()
