# Two games where scoreboard-derived points still miss the official score

Handoff for an agent to investigate. Context: the scoring repair in `backend/admin/xrapm/` derives stint points from the PBP scoreboard and checks them against official scores (`reports/xrapm_scoring_audit_20261108.json`). 31,255 of 31,257 games match exactly. These two do not. Both are currently excluded from training targets. Findings below were checked against `NBA_Data` files on 2026-11-10; "likely" marks inference, not proof.

## Game 1: `0020300778` (2003-04, 2004-02-18, WAS at NOH)

| Source | NOH | WAS |
|---|---|---|
| PBP scoreboard (nbastatsv3) | 120 | 101 |
| Official (`team_game_logs`, `box_score_traditional` teams, sum of player points) | 120 | 98 |

- The 3-point gap is the last PBP event of the game. Period 4, clock 0:00.00, WAS: "Jeffries 26' 3PT Jump Shot (8 PTS)", scoreboard goes 98 to 101.
- The box score gives Jeffries 5 points, 0 threes (PBP running total says 8). Box-score WAS player points sum to 98.
- Likely cause: a buzzer-beater that the officials waved off, but the PBP still logged it as made and moved the score.
- `linescores_2003-04.csv` has WAS `pts_ot_total_road = 3` and `pts_road = 101` (quarters 29+22+18+29 = 98) for a game that ended in regulation. So the linescore file also carries the phantom 3 points as "OT". Worth checking whether other consumers of `linescores` are affected.

Questions for the agent:
1. Confirm from another source (NBA.com box score or recap, other PBP source for the same game) that the shot was disallowed.
2. Decide the rule for such events. Options: drop a made shot at 0:00.00 of the last period when the official total disagrees by exactly that shot's value, or keep excluding the game. Do not force totals without evidence.
3. Check whether other games have a phantom last-second score that happens to match official totals by luck (the audit only flags totals that disagree).
4. Fix or flag the bogus linescore OT value.

## Game 2: `0022500029` (2025-26, 2025-11-07, CLE at WAS; WAS is home)

| Source | WAS (home) | CLE |
|---|---|---|
| PBP scoreboard (api_pbpv3) | 114 | 148 |
| Official (`linescores`, box score teams) | 115 | 148 |

- WAS is one point short. Player-level comparison shows the only mismatch is T. Johnson (person_id 1642848): box score 19 points (7 FGM, 3 3PM, 2 FTM on 3 FTA), PBP running total 18.
- In PBP, his free throw "1 of 1" in period 4 at 4:17 (action 717), after an and-one layup, is marked `MISS`. The box score's 2 made of 3 attempted implies that free throw was made.
- Likely cause: source PBP error on that free throw (made recorded as missed). The scoreboard columns never advance for it, so the pipeline cannot recover the point from the score.
- This PBP file is not in clock order by action number (corrections appended late, e.g. period-1 events with action numbers after period-2 ones). The new scorer already handles that. It is not the cause here.

Questions for the agent:
1. Confirm with a second source that the free throw was made.
2. If confirmed, decide whether to patch (a small manual-override table keyed by game and action number, with a note) or keep excluding. The point would belong to the 4:17 stint.
3. Add a diagnostic that compares per-player points in PBP with the box score for any game that fails reconciliation, as done here. It finds the culprit in one step.

## Impact

Two games out of 31,257. Negligible for model quality either way. The value is in the pattern: a late phantom score (game 1) and a made/miss flip (game 2) are the two failure modes to expect in future seasons. Cheap guard: keep the existing reconciliation failure and add the player-level diagnostic to the build log.

## Reproduce

```python
# Run with /opt/miniconda3/envs/gla_admin/bin/python from NBA_Data/
import pandas as pd
a = pd.read_parquet('PBPdata/nbastatsv3/regular/nbastatsv3_2003.parquet')   # game 1
g = a[a.gameId.astype(str).str.zfill(10) == '0020300778']
a = pd.read_csv('PBPdata/api_pbpv3/regular/api_pbpv3_2025.csv', low_memory=False)  # game 2
g = a[a.gameId.astype(str).str.zfill(10) == '0022500029']
```

Official scores: `linescores/linescores_<season>.csv`, `team_game_logs/team_game_logs_<season>.csv`, `box_score_traditional/box_score_traditional_v3_{teams,players}_<season>.csv`.
Note: `team_game_logs_q1/q2/q3/q4/h1/h2` files hold period-only totals; do not use them as the final score.

## Addendum: six more mismatches in a full rebuild (2026-11-10)

A full rebuild of all 26 regular seasons with the repaired pipeline (`build-xrapm-base --stage all --overwrite`, new output root) flagged these games as well, so 8 games fail reconciliation, not 2. The 2026-11-08 audit (which reused cached events and stint boundaries) listed only the first two. Stint totals vs official (`team_game_logs`); all six are flagged `scoring_valid = False` and excluded from training:

| Season | Game | Stints (home-away) | Official | Off by |
|---|---|---|---|---|
| 2001-02 | `0020100064` | 109-93 | 109-92 | road +1 |
| 2002-03 | `0020200752` | 101-106 | 101-104 | road +2 |
| 2009-10 | `0020900086` | 77-86 | 76-86 | home +1 |
| 2012-13 | `0021200846` | 98-102 | 98-101 | road +1 |
| 2022-23 | `0022200339` | 97-105 | 96-105 | home +1 |
| 2023-24 | `0022300512` | 110-132 | 110-131 | road +1 (valid-lineup share 0.89) |

Same questions apply. Likely the same two patterns (a phantom or disallowed score, or a made/miss flip), but none were diagnosed. Use the player-level box-score comparison from the Game 2 section on each. Also find out why the audit and the rebuild disagree on which games fail.
