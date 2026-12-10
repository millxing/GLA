# xRAPM Lineup Repair Implementation Plan

**Goal:** Recover historical lineup identities from names and event evidence without arbitrary player choices.

**Architecture:** Keep reconstruction offline and preserve its public DataFrame interface. Retain ambiguous name candidates, solve team-period lineup transitions against substitutions and on-court actions, and emit only identities shared by all feasible solutions. Confirmed nonparticipants are excluded. Uncertain or inconsistent periods are explicitly invalid. Shared matrix checks prevent those rows entering training.

**Tech stack:** Python, pandas, unittest; local NBA_Data mirror for full-season replay.

- [ ] Add regression fixtures in `backend/test_xrapm_lineups.py`: suffixes, historical names, mononym, long prefixes, compound surnames, same-team ambiguity, split substitutions, DNP exclusion and unsatisfiable periods. Run against existing code and confirm failures.
- [ ] Repair `backend/admin/xrapm/lineups.py`: candidate name index, historical aliases by ID, period transition solver with backward pruning, no arbitrary tie-break, explicit uncertainty. Preserve existing tests except the test that currently assumes an underdetermined period is certainly valid.
- [ ] Preserve reliable first-period starter evidence only when exactly five are marked. Treat blank/overcomplete position-derived flags as untrusted. Do not select by minutes as a guessed lineup.
- [ ] Propagate validity to possessions and reject malformed/explicitly invalid identities before matrix centering. Adapt synthetic matrix tests to valid five-player fixtures and add exclusion assertions.
- [ ] Replay full 2013–14, 2014–15, 2016–17 and 2024–25 seasons against the retained baseline. Investigate residual failures and check player-minute consistency. Expand historical replay if runtime permits.
- [ ] Record results and remaining source-data limitations in `XRAPM_PIPELINE.md` and a repair report. Do not overwrite existing model artifacts with a partial rebuild.

Execute inline in the current workspace; preserve all pre-existing unrelated work. No additional agents or separate checkout are needed for this repair.
