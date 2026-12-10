# xRAPM lineup repair — 2026-11-08

The repair is implemented. It fixes the name-matching failures and replaces arbitrary starting-lineup choices with reconstruction from the recorded events.

## What changed

- Suffixes no longer hide surnames: Butler, Bullock, Porter, Jones and similar names resolve correctly.
- Compound surnames and longer first-name abbreviations are recognized, including Mbah a Moute, Shaw. Williams, Mark Morris and Marc Morris.
- An explicit player-ID alias table covers Nene, Kanter/Freedom, McClellan/Mac, Artest/World Peace, Pendergraph/Ayres, and reversed-order Asian names seen in these files. This includes Yao Ming, Yi Jianlian, Ha Seung-Jin, Zhou Qi, Wang Zhi-zhi and Yang Hansen.
- Ambiguous names retain all candidates. The reconstruction checks possible lineups against substitutions and on-court actions throughout the period. Later evidence can identify an earlier entrant. It accepts only identities shared by all feasible paths; it does not guess by player ID or minutes.
- Zero-minute players are excluded unless an actual action or explicit substitution establishes participation. This permits genuine fractions-of-a-second appearances rounded to 0:00 in the box score.
- Technical fouls and team turnovers are not mistaken for evidence of a player being on court. Same-clock corrections and split substitutions are handled without invalidating an otherwise reconstructable period.
- Lineup intervals preserve chronological event order, including zero-duration intervals between same-clock substitutions. Raw action numbers are retained for diagnostics but are not assumed to be chronological. Possessions retain their segment ID through parquet reloads and stint aggregation.
- Both regression matrix builders reject incomplete, duplicated, overlapping, nonpositive, or explicitly invalid player sets before calculating their baseline. New base metadata records reconstruction version 2 and game-time coverage.

## Full-season verification

All 26 locally available regular seasons, 2000-01 through 2025-26, were replayed: 31,257 selected games, with no missing lineup outputs. Every season resolves more than 99% of emitted game time. These are **time-weighted** figures, not percentages of segment rows.

| Season | Selected games | Before | After |
|---|---:|---:|---:|
| 2013-14 | 1,230 | 90.701% | 99.751% |
| 2014-15 | 1,230 | 90.300% | 99.683% |
| 2016-17 | 1,230 | 91.197% | 99.753% |
| 2024-25 | 1,231 | 98.640% | 99.744% |
| 2025-26 | 1,231 | 98.762% | 99.632% |

The same cached canonical inputs were used for the before/after comparison. Game selection follows the existing regular-season filter; no attempt was made here to repair missing source games or redefine season eligibility. Zero-duration intermediate states contribute no game time. Row counts differ because the repaired format preserves period and event boundaries.

## Independent identity check

For the 31,413 player-game box rows in the selected 2014-15 games, mean absolute reconstructed-playing-time error fell from **40.92 seconds to 0.82 seconds**. This includes unresolved intervals as missing known-player exposure; it is not a claim of independently labeled ground truth for every stint.

The old reconstruction assigned positive time to 12 zero-minute box entries. The repair leaves only two: explicitly recorded appearances lasting 0.3 and 0.1 seconds. It no longer assigns whole quarters to DNPs. In game 0021400010 it no longer places Nazr Mohammed on court; the unknown fifth player is left unresolved rather than replaced with another guess.

## Verification and remaining limits

The focused suite, including the concurrently added scoring tests, passes 59 tests. The full CLI was exercised through canonical tables, lineups, possessions and stints on 80 games of 2014-15 using `/tmp/gla_lineup_repaired_pipeline`. Regressions cover historical aliases, surname ambiguity with and without later evidence, DNP exclusion, unsatisfiable periods, split rows, free throws between split rows, same-clock shots, appended/corrected action numbers, parquet roundtrips and invalid training rows.

Some periods remain ambiguous or internally inconsistent. Those produce explicit errors (including the failing source event for an inconsistent period), not fabricated lineups. Missing PBP cannot always be recovered from names alone.

The workspace also received concurrent scoring changes. Those were preserved, and their tests were run alongside the lineup tests. Scoring units and score-reconciliation changes are separate from the lineup coverage figures above.

## Files and replay

Implementation: `backend/admin/xrapm/lineups.py`, plus lineup attribution/validity integration in `possessions.py`, `stints.py`, `design_matrix.py` and `pipeline.py`. Regressions: `backend/test_xrapm_lineups.py` and updated regulation-size fixtures in `backend/test_xrapm_pipeline.py`.

Small per-season summaries, five before/after baselines and the minute audit are preserved in [xrapm_lineup_repair_20261108](xrapm_lineup_repair_20261108/). The scratch parquets remain under `/tmp/gla_lineup_investigation`. The final additional Yang Hansen alias affects only 2025-26; its player ID was checked absent from the other 25 seasons, and that season was replayed again. Per-run source fingerprints are retained. A final correction to the event-order boundary at period starts changes attribution metadata only; it does not change reconstructed identities or time coverage, and the multi-period regression plus full CLI replay pass.

Replay a season from the repository root:

```bash
/opt/miniconda3/envs/gla_admin/bin/python reports/xrapm_lineup_repair_20261108/replay.py 2014-15
```

The replay utility uses configured local NBA_Data and scratch paths at its top. Optional second argument `80` limits games. It writes scratch outputs, never NBA_Data. Existing trained ratings were not overwritten; future base builds use the repaired reconstruction.
