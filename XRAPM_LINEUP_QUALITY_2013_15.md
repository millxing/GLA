# xRAPM Lineup Quality: 2013-15 (and everywhere else)

**Repair implemented 2026-11-08:** see [measured results and remaining source-data limits](reports/XRAPM_LINEUP_REPAIR_20261108.md). The investigation and suggested work below are the original pre-repair handoff.

Handoff for an agent investigating and fixing lineup-reconstruction failures in the xRAPM pipeline. Read `XRAPM_PIPELINE.md` first for context on what the pipeline does.

## The problem in one paragraph

xRAPM needs to know which 10 players were on the court at every moment. `backend/admin/xrapm/lineups.py` rebuilds this from the starters plus substitution events in play-by-play (PBP). When a substitution can't be understood, a team is left with 4 or 6 players on the floor. Those stretches are flagged `valid_lineup = False` and dropped from the regression. Those seasons therefore lose more data, and players on the affected teams get less (and possibly biased) evidence.

## How bad is it

Full-season lineup validity from the proof run (see `XRAPM_PIPELINE.md`, "Data Quality Notes"):

| Season | Valid |
|---|---|
| 2013-14 | 88.5% |
| 2014-15 | 88.0% |
| 2016-17 | 89.5% |
| 2017-18 | 91.7% |
| 2015-16 | 92.0% |
| 2018-19 | 93.7% |
| 2012-13 | 93.8% |
| 2021-22 | 96.1% |
| 2024-25 | 98.5% |
| 2025-26 | 98.6% |

Note that 2016-17 through 2018-19 are also poor. "2013-15" is the worst stretch, not the only one.

The proof-run outputs are no longer on disk (`/tmp/gla_xrapm_full_clean` is gone), so these numbers come from the doc. The fresh sample below was re-measured.

### Fresh sample (first 80 games of each season)

Re-run on 2026-11-08 with `--stage lineups --max-games 80`. This is a small, early-season sample, so treat the numbers as indicative only.

| Season | Games with any invalid segment (of 80) | Valid share of game time |
|---|---|---|
| 2012-13 | 13 | 96.8% |
| 2013-14 | 27 | 90.3% |
| 2014-15 | 31 | 88.9% |
| 2015-16 | 27 | 93.9% |
| 2018-19 | 25 | 93.4% |
| 2024-25 | 8 | 97.2% |

In every sampled season, the invalid segments are almost all one team at 4 players (or 6) and the other at 5. The recorded `error` strings are only two kinds:

- `sub_in_unresolved`: the name in the substitution text could not be matched to a box-score player.
- `sub_out_not_on`: the player being subbed out was not in our lineup. This is a **knock-on effect** of the first kind. After an unresolved sub-in the lineup is wrong, so the next sub involving that player does not line up.

So there is one root cause: **name matching between PBP substitution text and box-score names**.

## Root causes found

PBP substitution text looks like `SUB: Kanter FOR Booker`. The code matches those short names against aliases generated from box-score first/family names (`_name_aliases` in `lineups.py`). Checked against 2014-15 box and PBP data, these patterns fail:

| # | Pattern | PBP says | Box score has | Why the alias logic misses it |
|---|---|---|---|---|
| 1 | Generational/other suffix on the family name | `Jones`, `Butler`, `Ennis` | `Perry Jones III`, `Jimmy Butler III`, `James Ennis III` (also `Marcus Morris Sr.`) | Aliases for suffix names never include the bare surname without the suffix |
| 2 | Name changed after the fact | `Kanter` | `Enes Freedom` (2014-15 box data uses the current name) | No alias between old and new name. Needs a small alias table. |
| 3 | Mononym used as first name | `Nene` | `Nene Hilario` | First name alone is never an alias |
| 4 | Multi-word surname | `Mbah a Moute` | `Luc Mbah a Moute` | Only the last one or two words are aliased, so a three-word surname is missed |
| 5 | Abbreviation longer than 3 letters | `Shaw. Williams`, `Mark Morris` | `Shawne Williams`, `Markieff Morris` / `Marcus Morris Sr.` | First-name prefixes only go up to 3 letters. `Mark Morris` is also ambiguous between two Morrises. |

I confirmed by calling `_name_aliases` that none of these PBP strings is in the alias set for the matching box name.

These are the most frequent unresolved sub-ins in the 2014-15 sample (46 distinct strings in 80 games):

```text
SUB: Kanter FOR Booker               100 error rows, 6 games
SUB: Shaw. Williams FOR McRoberts     66, 4 games
SUB: Jones FOR Roberson               64, 4 games
SUB: Bullock FOR Barnes               41, 2 games
SUB: Nene FOR Humphries               36, 2 games
SUB: Ennis FOR Deng                   31, 4 games
SUB: Butler FOR Snell                 29, 3 games
SUB: Mbah a Moute FOR Wroten          25, 2 games
```

(`Bullock` and the rest of the tail were not diagnosed.)

**The suffix bug is not era-specific.** It also hits 2024-25: `SUB: Butler FOR Rozier` (Jimmy Butler III) is the top unresolved string there. Fixing pattern 1 helps every season.

## Suggested work

1. Fix the alias generator for patterns 1, 3, 4 and 5. These are code changes in `_name_aliases`.
2. Add a small explicit alias table for renamed players (pattern 2). Search the box data for other players whose current name differs from what PBP used at the time.
3. Handle ambiguity safely. `_name_index` drops any alias that maps to more than one player on the team, which is correct. Prefer a wrong-free miss over a wrong match.
4. Measure before and after. Re-run lineup reconstruction and compare valid-time share per season on the **full** season, not just 80 games.
5. Check the fallback path. When a name still fails to resolve, consider inferring the missing player by elimination. If the lineup is at 4 and the box score has exactly one plausible candidate who is not on the floor, that is likely the player. Do this carefully because it can introduce wrong lineups.
6. After the fix, regenerate downstream artifacts for the affected seasons: lineups, possessions, stints, training, and rolling snapshots. Update the validity table in `XRAPM_PIPELINE.md`.
7. Add unit tests in `backend/test_xrapm_pipeline.py` for each pattern above, using the real examples.

Not yet measured: how much of the remaining invalid time is caused by these alias problems versus other causes (for example missing or late PBP events, or period-start inference failures). Measure that after the alias fix. Not all of the 2013-15 gap is necessarily name matching.

## Reproduce

Run from the GLA repo root. Use a scratch `--output-root` so nothing lands in `NBA_Data`.

```bash
/opt/miniconda3/envs/gla_admin/bin/python backend/admin/cli.py \
  --repo-dir /Users/robschoen/Data/NBA_Data \
  build-xrapm-base --season 2014-15 --phase regular --stage lineups \
  --max-games 80 --output-root /path/to/scratch --overwrite
```

Then read `intermediate/lineups/regular/2014-15.parquet`. Invalid segments have `valid_lineup == False`. The `error` column holds the strings above, and `home_players` / `away_players` are the reconstructed lineups. Drop `--max-games` for a full season.

## Why it matters

Every ridge-regression stint that is dropped is information thrown away. Losing about 12% of game time in 2013-15 mainly makes those seasons noisier. Worse, the loss is not random: it concentrates on teams with players who have suffixes, mononyms or renamed identities. That can bias those specific players' ratings.
