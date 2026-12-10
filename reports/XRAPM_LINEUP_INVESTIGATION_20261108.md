# xRAPM lineup reconstruction investigation — 2026-11-08

The name-resolution diagnosis is substantially correct, but the proposed repair is incomplete. Two additional defects matter: malformed lineups enter the joint offense/defense model, and a five-player lineup can contain an unsupported player. Fix those alongside aliases before regenerating ratings.

This investigation changed no application code or NBA_Data artifacts. Experimental changes were applied in memory and outputs written under `/tmp/gla_lineup_investigation`. Small evidence files and the replay harness are preserved in [xrapm_lineup_investigation_20261108](xrapm_lineup_investigation_20261108/).

## Evidence and scope

Used the local NBA_Data mirror, existing loaders and canonicalizers, and the real `reconstruct_game_lineups` function. Compared the unchanged implementation against an experimental alias generator on every game selected by the existing regular-season filter in four seasons. Both variants used identical inputs and inference logic. This isolates the alias intervention; it does not establish ground-truth lineup identity.

Experimental rules: retain existing aliases; strip terminal Jr/Sr/II/III/IV/V and regenerate aliases; generate remaining surname tails and all first-name prefixes; add Nene for Nene Hilario and Enes Kanter aliases for Enes Freedom. Existing team-level uniqueness filtering was retained. This is a diagnostic prototype, not a production-ready resolver.

| Season | Games | Valid segments, existing → experiment | Valid game time, existing → experiment | Unresolved sub-in events, existing → experiment |
|---|---:|---:|---:|---:|
| 2013–14 | 1,230 | 88.454% → 97.571% | 90.701% → 98.233% | 1,311 → 194 |
| 2014–15 | 1,230 | 88.045% → 98.593% | 90.300% → 98.851% | 1,215 → 107 |
| 2016–17 | 1,230 | 89.528% → 99.319% | 91.197% → 99.444% | 1,112 → 33 |
| 2024–25 | 1,231 | 98.462% → 98.357% | 98.640% → 98.603% | 78 → 99 |

Valid time is sum of valid segment durations divided by total emitted segment duration. Segment validity is the unweighted share of segment rows. The original handoff's full-season percentages match **segment** validity exactly. They should not be described as percentages of game time lost. The 2024–25 game count follows current `build_games` filtering; this investigation did not redefine season eligibility.

The historical recovery is large. Recent coverage slightly decreases because additional aliases expose ambiguous surnames that the old alias set did not represent. Neither higher nor lower coverage alone proves correctness.

The first-80-game 2014–15 baseline independently reproduced 31 affected games and 88.853% valid time. The experiment produced 4 affected games and 99.031% valid time. Counting actual PBP substitution events gives 101 unresolved sub-ins before and 6 after, rather than counting repeated error strings on subsequent segment rows.

## Confirmed defects

### 1. Invalid possessions enter the current xRAPM model

[`build_total_rapm_matrix`](../backend/admin/xrapm/design_matrix.py) filters stints on `valid_lineup`. `build_offdef_possession_matrix` does not filter invalid rows or check lineup sizes. [`parse_game_possessions`](../backend/admin/xrapm/possessions.py) does not carry a validity flag into its output. Both season-end and rolling training call the off/def builder directly. Thus the handoff's statement that bad lineups are dropped from the regression applies to the stint path, not the current joint model.

Direct reproduction: supply one possession with four offensive players, five defenders, and `valid_lineup=False`. The off/def matrix still contains one training row with nine nonzeros. The assertion that zero rows should be emitted fails.

Actual first-80-game 2014–15 possession parsing yields 16,131 possessions, including 1,794 with a non-five-player side (11.12%). The alias experiment reduces this to 157 (0.97%). These counts measure malformed player counts, not all possible identity errors. Parquet-loaded player arrays were converted to Python lists for this scratch replay, matching the parser's normal in-memory inputs.

**Recommendation, first priority:** carry segment identity/validity and its reason into possessions; filter before estimating the centering baseline or building either matrix. Add defensive checks for five distinct positive IDs on each side, disjoint teams, roster membership, and known-invalid provenance. Do not silently accept a contradictory flag merely because the counts are five. Report excluded rows and possessions. Add regressions proving both training paths reject the same bad evidence.

### 2. Alias gaps are real, but unrestricted expansion is insufficient

[`_name_aliases`](../backend/admin/xrapm/lineups.py) fails the listed suffix, mononym, multiword surname, renamed-player and long-prefix examples. The undiagnosed `Bullock` and `Porter` cases are Reggie Bullock Jr. and Otto Porter Jr., also suffix failures.

`Mark Morris` is not ambiguous between Marcus and Markieff under proper prefix matching: `mark` is a prefix of Markieff, not Marcus. `Marc Morris` matches Marcus. Bare `Morris` is ambiguous.

Residual examples in the full-season experiment:

- 2013–14: `Williams` with both Elliot Williams and Michael Carter-Williams in the team roster; `Morris` with both twins.
- 2014–15: `Robinson` with Thomas Robinson and Glenn Robinson III; bare `Morris`.
- 2016–17: `McClellan` while the box score calls player 1627815 Sheldon Mac. This is another confirmed historical alias, beyond Kanter/Freedom (202683).
- 2024–25: `Jackson` with GG Jackson and Jaren Jackson Jr.; `Jones` with Kai Jones and Derrick Jones Jr. New suffixless aliases expose these collisions.

**Recommendation:** normalize suffixes before generating abbreviated forms. Retain structured first/family names and meaningful hyphens rather than treating every last token as equally authoritative. Support arbitrary first-name prefixes without fuzzy spelling guesses. Store historical names and special mononyms as explicit aliases keyed by stable player ID, with source notes. Preserve ambiguous candidate sets instead of discarding them from the index: filter by team/game roster, then by reliable on/off-court and same-clock substitution constraints. Accept a match only when one candidate remains; otherwise retain an explicit unknown. Use the same resolver for period inference and event replay, which currently differ in how they prefer outgoing person IDs versus description matches.

Do not make every first name a general alias to solve Nene. Do not introduce approximate/fuzzy matching as the first repair.

### 3. Period inference can silently choose the wrong five

[`_infer_period_start_lineup`](../backend/admin/xrapm/lineups.py) includes every box-score player in its pool, including DNPs. If multiple starting sets satisfy its constraints, it picks one using player-ID ordering. If none work, reconstruction silently retains the previous lineup. Validity subsequently checks only counts.

Concrete example: game `0021400010`, Chicago, period 1. With the alias experiment, six starting lineups satisfy the existing constraints. The selected lineup includes Nazr Mohammed (1737), whose box entry has missing minutes, canonicalized to zero. He remains in the emitted lineup from elapsed 0 through at least 364 seconds, marked valid. In an audit of the 80-game sample there were 648 solved team-periods, of which two had multiple solutions, and eight team-periods with no solution. These are solver outcomes, not eight independent missing-PBP diagnoses.

The supposed starter flag is also unsafe: `build_box_player_game` treats every nonblank `position` as a starter. Chicago has ten flagged starters in this game, so this source field cannot be trusted as a five-starter indicator. Even a correct starter set is currently overwritten by first-period inference.

**Recommendation:** exclude confirmed DNPs, validate that any starter source really identifies five starters, and anchor period 1 only when that evidence is trustworthy. For later periods, constrain candidates with participant and substitution evidence and use minutes as a consistency check. Distinguish unique, ambiguous, and unsatisfiable inference results; do not resolve ties by numeric player ID or silently carry a lineup through a failed period reset. Reconcile reconstructed player seconds with box minutes, allowing documented clock/rounding tolerances. Ordinary on-court actions should agree with the reconstructed identities; bench technicals and other nonparticipation events need separate handling.

## Other changes needed for a trustworthy repair

1. **Make ordering explicit.** `_lineup_for_elapsed` includes both ends of a segment and chooses the first match; stints use half-open intervals. At a substitution timestamp the possession parser can choose the preceding lineup. Use event-number-aware lineup transitions and a shared boundary contract. Same-clock fouls, free throws and split substitutions require event order, not just a blanket choice of before/after by clock. Add fixture tests for these cases.
2. **Do not guess the missing fifth player from the whole bench.** Four known players usually leave multiple bench candidates. Use elimination only when evidence leaves a unique feasible identity; record its provenance and reject contradictions. Resolving both sides of a same-clock batch together can safely settle cases such as `Morris FOR Morris Sr.` if the outgoing identity and other constraints establish uniqueness.
3. **Replace cumulative error strings with event diagnostics.** Log one record per event: candidate IDs, resolution method, before/after roster, failure reason, game/period/clock/event number. Store segment-level uncertainty separately and report both event counts and affected time. Current `errors[-3:]` strings persist into later valid segments and can obscure the initiating failure.
4. **Test identities, not only counts.** Cover every reported alias, Sheldon Mac/McClellan, same-team collisions, confirmed DNP exclusion, unknown and ambiguous period starts, split substitutions, and same-clock possession assignment. The existing xRAPM suite passes all 21 tests despite the two independently reproduced failures described above.
5. **Measure several denominators.** Publish segment share, game-time share, possession share, and player/team retained exposure. Also report minute discrepancies, participation contradictions, inference ambiguity, and unknown IDs. A high five-versus-five percentage is insufficient.

## Rollout and downstream regeneration

Implement the shared training gate and deterministic name repairs first, followed by period-inference safeguards and boundary fixes. Keep a fixed set of real-game fixtures to compare identities, not merely coverage. Run all seasons in scratch output before promoting results; the four-season experiment is diagnostic evidence, not a complete acceptance run.

Rebuild canonical tables if starter/name schema changes, then lineups, possessions and stints for all affected seasons. Because the proposed alias and validity policy is shared, test all 26 seasons. Refit season models, historical priors, dependent later-season models, rolling snapshots and game predictions; retraining only 2013–15 is insufficient because historical data feeds later models. Record code/input fingerprints and output versions to prevent stale intermediate/model mixtures.

Re-run walk-forward validation, including the actual joint off/def estimator. Current `validate_xrapm` compares stint-based estimators, while current exported totals come from the joint off/def estimator; its acceptance result is not direct validation of those exported ratings. No model retraining or rating-change analysis was performed here, so improved lineup coverage should not yet be presented as improved predictive accuracy.

## Reproduction and retained artifacts

Baseline suite (passed, 21 tests):

```bash
/opt/miniconda3/envs/gla_admin/bin/python -m unittest backend/test_xrapm_pipeline.py -q
```

Replay each full-season alias experiment from the repository root:

```bash
/opt/miniconda3/envs/gla_admin/bin/python reports/xrapm_lineup_investigation_20261108/investigate.py 2014-15
```

Substitute 2013-14, 2016-17 or 2024-25. Optional second argument `80` limits the game sample. The harness is an investigation utility with local input/output paths configured at its top. It writes only scratch files and modifies alias behavior only within its Python process. Summaries and the sample inference/possession audits are retained alongside it. Full scratch parquets are not committed or copied into NBA_Data.
