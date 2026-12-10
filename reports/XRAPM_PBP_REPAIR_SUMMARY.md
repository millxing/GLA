# Play-by-play lineup repair: findings, fixes, and recommendations

## Main conclusion

The lineup problem was largely fixable, and the repair is implemented in the **xRAPM pipeline**. It has **not** been applied to every calculation that uses play-by-play (PBP) data.

The original PBP files were not rewritten. The repair changes how xRAPM interprets those files to determine which players were on court.

## What I found

### Player names did not consistently match

Substitution descriptions often use shorter or historical names, while the box scores use fuller or updated names. For example:

| Substitution text | Box-score name |
|---|---|
| Butler | Jimmy Butler III |
| Bullock | Reggie Bullock Jr. |
| Kanter | Enes Freedom |
| Nene | Nene Hilario |
| McClellan | Sheldon Mac |
| Ming | Ming Yao |

When an incoming player could not be identified, the old code could remove the outgoing player without adding the replacement. That left a four-player lineup and could cause additional errors in later substitutions.

### Some names genuinely are ambiguous

Bare surnames such as Morris, Robinson, Jackson, or Jones can refer to multiple players on the same team. Name matching alone cannot always identify the right player.

However, the surrounding events often settle the question: who was already on court, who left, and which player subsequently took a shot, collected a rebound, or committed a turnover.

### Starting-lineup inference sometimes guessed

When several possible lineups satisfied the old rules, the code selected one partly by numeric player-ID order. It also included players who had not played among its candidates.

In one real game, it assigned an entire quarter to Nazr Mohammed despite his zero-minute box-score entry. The lineup contained five players and was marked valid, but one of those identities was unsupported.

### Event ordering mattered

Several substitutions can occur at the same clock time. Some PBP corrections are also appended with action numbers that do not follow chronological order.

Using clock time alone, or assuming action numbers were always chronological, could assign an event to the wrong lineup. Technical fouls against bench players and team turnovers also needed to be distinguished from ordinary player participation.

### Invalid lineups were not excluded consistently

The stint regression excluded flagged invalid lineups, but the joint offense/defense regression used for current xRAPM ratings could accept possessions containing incomplete player sets.

## What I fixed

### Name resolution

The xRAPM reconstruction now recognizes suffixes, compound surnames, longer first-name abbreviations, and explicit historical or reversed-order names. Special aliases are tied to stable NBA player IDs.

It preserves multiple candidates when a name is ambiguous rather than silently choosing one.

### Reconstruction from event evidence

The reconstruction checks possible lineups against substitutions and player actions throughout each period. Later events can resolve an earlier ambiguous substitution.

It accepts identities supported by all remaining feasible possibilities. It no longer chooses an arbitrary fifth player to complete a lineup.

Players with zero recorded minutes are excluded unless an actual action or explicit substitution establishes participation. This still permits genuine appearances lasting fractions of a second that the box score rounds to 0:00.

### Same-clock events and corrections

The repaired lineup intervals preserve chronological event order, including transitions within a stopped clock. Possessions retain their lineup segment assignment through saving, reloading, and stint aggregation.

Technical fouls, team events, split substitution rows, and supported same-clock corrections receive separate handling.

### Training checks

Both regression matrix builders now reject incomplete, duplicated, overlapping, nonpositive, or explicitly invalid player sets before calculating their baseline.

The pipeline also records its lineup reconstruction version and time-weighted lineup coverage.

## How I checked the repair

I replayed all 26 locally available regular seasons, covering **31,257 selected games**. Every season resolved lineups for more than **99% of emitted game time**.

The detailed before/after measurements are in [the repair report](XRAPM_LINEUP_REPAIR_20261108.md). Its percentages measure game time, not the share of segment rows. The original handoff's headline full-season percentages measured segment rows instead.

I also compared reconstructed playing time with the independently recorded box-score minutes. In the selected 2014–15 games, mean absolute error fell from **40.92 seconds to 0.82 seconds per player-game**. The false multi-minute appearances assigned to zero-minute players disappeared. Two explicitly recorded appearances lasting 0.3 and 0.1 seconds remained.

At completion of the repair, 59 focused tests passed, including the concurrent scoring tests. A scratch CLI run also completed canonical-table, lineup, possession, and stint generation for 80 games.

These checks establish a substantial improvement in lineup reconstruction. They do not independently certify every PBP event or prove that every reconstructed identity is correct. A small amount of ambiguous or contradictory source data remains explicitly unresolved.

## What this repair does—and does not—cover

The repaired reconstruction is implemented in `backend/admin/xrapm/lineups.py`, with integration into xRAPM's possession, stint, and training code.

Other parts of the app do not automatically benefit. In particular, `backend/services/pbp_boxscore.py` has separate lineup-reconstruction code used for PBP-derived player box scores, including minutes and plus/minus. That code has not received this repair.

The verification runs wrote scratch outputs. **Existing trained xRAPM ratings were not replaced.**

Concurrent scoring changes were preserved and tested alongside the lineup work. Those scoring changes are separate from the lineup coverage measurements described here.

## What I recommend

### 1. Rebuild existing xRAPM results

Rebuild the underlying lineup, possession, and stint tables with the repaired code, then recalculate the ratings and their dependent rolling snapshots and predictions.

Because historical seasons feed later models and priors, this should cover the historical range rather than only 2013–15.

### 2. Make lineup reconstruction a shared component

Use one repaired source of on-court player identities across the app. The xRAPM code and PBP player-box-score code currently maintain separate reconstruction logic and can disagree.

This should be a deliberate integration with regression tests. Simply rerunning the other calculations now would still use their existing reconstruction code.

### 3. Rebuild other lineup-dependent results after that integration

Review calculations that depend on who was on court, such as reconstructed player minutes, plus/minus, on/off statistics, or lineup-specific results. Recalculate the affected outputs after their code uses the shared repair.

There is no reason to assume that every PBP-derived result is wrong or that everything needs rebuilding.

### 4. Leave unrelated calculations alone unless a separate issue is found

| Calculation | Recommendation because of this lineup repair |
|---|---|
| Existing xRAPM ratings and dependent outputs | Rebuild and recalculate. |
| Other lineup-dependent PBP calculations | Integrate and verify the repair first, then rebuild affected outputs. |
| Statistics read directly from individual events, such as shot locations | This repair alone does not establish a need to recalculate them. |
| Standard four-factor contributions and team summaries calculated from box scores/team logs | No recalculation is needed because of this lineup repair. |

### 5. Keep unresolved cases visible

Do not force a fifth player into a lineup merely to improve coverage. Preserve uncertainty and retain diagnostic information so remaining source-data problems can be investigated individually.

## Supporting records

- [Detailed repair results and verification](XRAPM_LINEUP_REPAIR_20261108.md)
- [Original investigation](XRAPM_LINEUP_INVESTIGATION_20261108.md)
- [Per-season measurements, minute audit, and replay utility](xrapm_lineup_repair_20261108/)
- [Pipeline documentation](../XRAPM_PIPELINE.md)
