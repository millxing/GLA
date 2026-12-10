# xRAPM v2 research (2026-11-08)

Prototype that tests whether a better xRAPM can be built from data already in NBA_Data. Nothing in `backend/` or `NBA_Data/` was changed. All scratch outputs lived outside the repo; only code, results and the final CSV are saved here.

## Findings, in order of impact

1. **The stint points in the current pipeline are wrong.** `build_game_stints` takes points from the possession parser. Compared with official box scores, parsed points per game were 6–13 low in most seasons, and parsed game margins correlated only 0.3–0.6 with real margins. Recomputing each stint's points from the scoreboard (`score_home` / `score_away` in PBP) matches official game totals essentially exactly (99.6–100% of games exactly, every season).
   - Effect: RAPM trained on the old points and scored on true margins explains about 3% (tuning seasons) to 6% (test seasons) of held-out game-margin variance. Trained on corrected points, it explains about 19%.
   - Every validation result in `XRAPM_PIPELINE.md` (RMSE ties, "accepted: true") was measured against the corrupted target, so those conclusions don't hold.
2. **Units are half-scale.** The old stint target divides by combined possessions of both teams (`home_poss + away_poss`), not team possessions. Ratings come out about half the standard "points per 100 team possessions" scale. This is a large part of the narrow range in the old export.
3. **The old box prior was almost flat** (sd 0.12), and the old pipeline trained it on already-shrunk RAPM values. A new prior fitted directly on the stint outcomes (see Model) carries real signal.
4. **Model: RAPM with player covariates (a mixed model).** Each stint is regressed on the lineup sums of a player's box-score/bio features plus a ridge-penalized individual player effect:
   `rating = box-feature part + individual part`. The feature weights and the player effects are fitted jointly, so the prior is not trained on noisy, shrunk targets.

## Evaluation setup

- Target: game margin from reconstructed lineups, scored at game level (stint predictions summed by game).
- **Forecast (protocol A):** fit on prior seasons, score all games of the next season.
- **In-season (protocol B):** ratings for season T from T's own games plus history, scored on 20% held-out games of T. Box features for T are built only from the training games, so there is no leakage.
- Hyperparameters tuned on target seasons 2004-05 to 2014-15 ("dev"), then reported on 2015-16 to 2025-26 ("test", never tuned on).
- "R2" = reduction in game-margin squared error versus a no-player (home-court only) baseline.
- Significance = paired per-game squared-error difference, standard error across games.

| Setting | Plain RAPM (tuned) | New xRAPM | Paired z (dev / test) |
|---|---|---|---|
| Forecast, R2 dev / test | 11.7% / 12.2% | 14.0% / 16.0% | 6.1 / 11.1 |
| In-season, R2 dev / test | 18.8% / 18.7% | 19.8% / 20.5% (after calibration) | 4.1 / 7.9 |

The xRAPM gain is statistically solid but modest in-season (about +1 to +2 R2 points) and larger in the forecast setting (about +2 to +4). Most of the improvement over the old pipeline comes from fixing the target, not from the prior.

## Final settings

- Stints: lineups from the existing reconstruction (valid lineups only), points from the scoreboard, weights = stint seconds × game pace (official possessions per second). Rescaling parsed possession counts to official totals gave nearly the same result.
- Window: current season (weight 1) plus 7 prior seasons with decay 0.6 per season.
- Features: minutes-weighted blend of the current season and two prior seasons (weights 1 / 0.6 / 0.36) of shrunk per-36 box rates, TS%, 3PA and FT rates, minutes/starts, plus age, age^2, height, weight and missing-data flags, z-scored within season.
- Ridge: player effects `lambda = 8000` (units: team possessions); feature weights `lambda = 1e5`.
- **Calibration factor 0.867** applied to the final ratings. Held-out games showed the uncalibrated ratings were about 13–19% over-dispersed (slope 0.81–0.88; plain RAPM's slope was 1.0). The factor was fitted on the dev seasons only and improved the test seasons too (20.3% to 20.5%).
- Forecast variant (not exported): features from the previous two seasons only, window 8, decay 0.8, `lambda = 32000`, feature ridge 1e5.

## Scale of the output (`xrapm_v2_player_seasons.csv`)

Points per 100 team possessions versus an average player. For players with 1000 or more minutes: sd 2.24, 1st / 99th percentile -4.6 / +6.1, median season leader +7.8, median season worst -5.5. 2025-26 leaders: Jokić +8.5, Wembanyama +8.0, Gilgeous-Alexander +7.0.

CSV columns: `xRAPM` (calibrated), `RAPM_v2_unmixed` (plain RAPM on corrected data, `lambda = 4000`, not calibrated), `box_prior` and `xRAPM_resid` (the two parts of xRAPM, calibrated), `se` (approximate ridge standard error, calibrated, not a validated interval), `minutes`, `team_poss`.

## Things tried that did not help

- Garbage-time down-weighting: no effect.
- Possession-count versus time weights: time slightly better.
- Non-linear and interaction box features: worse out of sample.
- Feature ridge 300 (too weak) and 1e4 (slightly worse than 1e5).

## Known gaps and next steps

1. **Lineup validity is untouched.** The alias bug in `lineups.py` (see `XRAPM_LINEUP_QUALITY_2013_15.md`) still drops 3–12% of game time per season. Fixing it should help every season.
2. **No offense/defense split** in v2. The old joint possession-level split used the corrupted points and should be rebuilt on corrected possession attribution.
3. **Rookies and very low-minute players** lean on the box prior and can look extreme (for example some 2025-26 rookies near -6). This is a standard xRAPM feature but should be flagged in any UI.
4. **Bigs and rim protectors** (for example Queta, Duren, Robinson) rate well above plain RAPM. This comes from the box prior. It's plausible but worth reviewing with basketball judgement before publishing.
5. **Shot-quality targets** (replacing actual with expected shot value to cut shooting luck) were not tried. Shot data has no coordinates, only distance and type text.
6. To move into the pipeline: replace stint points with scoreboard deltas, fix the possession units, and replace the box-prior step with the joint mixed model.

## Files

- `rescore.py`: scoreboard-based stint points, official-possession scaling and fidelity check against box scores.
- `xr_lib.py`: loaders, box features, Gram/solve routines.
- `expA2.py` / `expB.py` / `expB3.py`: forecast and in-season experiments, calibration.
- `final.py`: season ratings. `build_all.sh`: builds the stint intermediates through the existing CLI.
- `an_A2.py`, `an_pairB.py`: result tables and paired tests.
- Paths in the scripts are hardcoded to the session scratch directory. Update `S` and `R` in `xr_lib.py` before re-running.

## Update: calibration diagnostic (open question)

The 0.867 factor is a patch, not an explanation. `expB4.py` (in-season) and `expA3.py` (forecast) regress actual game margin on the two parts of the rating separately:

| Setup | Box-score part | Player-effect part |
|---|---|---|
| In-season, tuning / test seasons | 0.85 / 0.88 | 1.03 / 1.02 |
| Forecast, tuning / test seasons | 0.82 / 0.88 | 1.29 / 1.38 |

A coefficient of 1.0 means the part is the right size. So the over-spread comes from the box-score part in both setups (about 12-18% too large). The player-effect part is right in-season and slightly too small in a forecast. The hypothesis that the same games feed both the box stats and the outcomes was tested and rejected (the forecast uses only prior-season stats and is still over-spread). Leading explanation, not proven: ordinary overfitting of the box-score weights. The CSV now includes `xRAPM_uncalibrated`. Whether to scale only the box-score part, or fix it inside the model, is undecided. No public xRAPM scale was verified.

## Update 2026-11-10: re-run on the repaired pipeline

The scoring and lineup repairs (see `XRAPM_SCORING_REPAIR_REPORT.md`, `reports/XRAPM_PBP_REPAIR_SUMMARY.md`) were run for all 26 regular seasons with `build-xrapm-base --stage all --overwrite` into a new scratch root (`.../scratchpad/xr3`). The v2 evaluation was then re-run on those stints. Settings were NOT retuned: they are the ones tuned on the old data, so this is a like-for-like check, not a best-case result.

**Rebuild.** All 26 seasons built without errors. 18 seasons match official scores in every game. Eight seasons have one game that does not reconcile (`0020100064`, `0020200752`, `0020300778`, `0020900086`, `0021200846`, `0022200339`, `0022300512`, `0022500029`); each is off by 1-3 points, flagged `scoring_valid = False` and excluded from training. The agents' audit listed only two of these. Details in `XRAPM_SCORING_MISMATCH_GAMES.md`. In 2025-26 about 290 of 1,231 games fail the separate possession-total check that feeds the offense/defense split (not used here).

**Caveat on comparing with the older table.** Repaired lineups cover more game time and the 8 games are excluded, so the held-out games differ slightly from the first run.

Each cell is % of held-out game-margin variance explained, tuning seasons (2004-05 to 2014-15) / test seasons (2015-16 to 2025-26). Old values in brackets.

| Setting | Plain RAPM | Box score only (no individual player effects) | xRAPM (box score + individual effects) |
|---|---|---|---|
| In-season, uncalibrated | 19.1 / 19.4 (18.8 / 18.7) | 16.8 / 17.9 | 18.8 / 20.0 |
| In-season, calibrated (xRAPM x0.82; box only x0.81; RAPM x0.98) | 19.1 / 19.4 | 17.7 / 18.8 | 19.8 / 20.75 (19.8 / 20.5) |
| Forecast (ratings from earlier seasons only), uncalibrated | 12.2 / 13.5 (11.7 / 12.2) | 12.9 / 15.2 | 13.8 / 16.1 (14.0 / 16.0) |

- In-season xRAPM gain over RAPM after calibration: +0.7 / +1.3 points (paired z = 2.7 / 5.8). Was about +1 to +2.
- Forecast xRAPM gain over RAPM: +1.6 / +2.6 points. Was +2.3 / +3.8.
- Cleaner lineups helped plain RAPM more than xRAPM, so the gap narrowed. xRAPM is still ahead in both settings and most useful where history matters (forecasts, early season).
- Box score only already beats plain RAPM in the forecast setting (12.9 / 15.2 vs 12.2 / 13.5). Adding individual effects adds about one more point.
- Calibration factor for xRAPM went from 0.867 to 0.822 (RAPM: 0.98). The over-spread of the box-score part is still there. Without calibration, xRAPM is slightly worse than RAPM on the tuning seasons in-season (18.8 vs 19.1).
- Numpy prints overflow warnings on every in-season fold. Results are finite; assumed to be a harmless BLAS quirk, not confirmed.
- Forecast settings used: window 8, decay 0.8, lambda 32000, feature ridge 1e5, features from the previous two seasons. RAPM picked its best grid cell on the tuning seasons (window 5, decay 0.6, lambda 8000).

**To re-run on the repaired data:** set `XR3=1` in the environment (`xr_lib.py` then reads `xr3/intermediate` and uses the pipeline's own scoreboard points and official-scaled possessions; weights are stint seconds x game pace). In-season: `XR3=1 WM=time python expB3.py`. Forecast: `XR3=1 V2=1 WM=time LAGS=2 FR=1e5 TAG=v3 python expA2.py`, then `python an_A2.py v3`.

### Retune on repaired data (2026-11-10, `expB5.py`, `an_B5.py` in scratch; in-season protocol)

Grid: window/decay (5/0.6, 8/0.6, 8/0.8), RAPM lambda (2000, 4000, 8000), xRAPM player-effect lambda (2000 to 16000), feature ridge (1e4, 1e5, 1e6), plus the box-score-only model at each feature ridge. Settings chosen on the tuning seasons, then read off the test seasons.

- **No meaningful gain from retuning.** The best settings are the old ones: RAPM window 8, decay 0.6, lambda 4000 (19.1 / 19.4); xRAPM window 8, decay 0.6, lambda 8000, feature ridge 1e5 or 1e4 (calibrated 19.8 / 20.7). Neighbouring settings are within about 0.1 to 0.3 points.
- **In-season, plain RAPM beats box score only** (19.1 / 19.4 vs 17.7 / 18.8 calibrated). In a forecast it is the other way round (RAPM 12.2 / 13.5, box only 12.9 / 15.2), because RAPM has no information on new players and the box score does.
- **The over-spread appears in the box-score-only model too** (calibration factor 0.81, same as combined xRAPM). So it is the box-score weights, not the way the two parts are combined. A model with about 20 weights fitted on tens of thousands of stints is unlikely to be overfitted in the usual sense, so the earlier "ordinary overfitting" explanation looks weak. Cause still unknown.
- **Scaling only the box-score part buys nothing over one overall factor.** Fitted separately on the tuning seasons: box-score part x0.79 to 0.80, player-effect part x0.90 to 0.99 (at lambda 8000). Resulting scores: 19.8 / 20.77 (separate) vs 19.8 / 20.75 (one factor). A larger player-effect lambda (16000) with separate scaling scored a little higher (20.1 / 20.9) but needs the player part scaled up (x1.25), which is the opposite direction, so not adopted.
- **Untested explanations for the over-spread:** (1) in-season, the training stints' box features come from the same games used to fit the weights (same-game contamination); the earlier forecast check did not support this but is not conclusive; (2) additivity: five high-usage players on court overlap, so lineup sums overstate; (3) the value of a stat changes across eras while the window pools 8 seasons. Cheap next checks: calibration slope per season for box-only; cross-fitted training features (features for each training fold built from the other folds).
