# Eight-Factor Contribution Baseline Drift: Diagnosis & Recommendations

**Date:** 2026-12-09  
**Scope:** Extra Pass Analytics (GLA) — Contribution Analysis (CA), League Top Contributors, and Game Analysis (GA)  
**Triggering example:** Boston Celtics, 2026–27 regular season through December 8, 2026 (24 games)

---

## 1. The Problem

In the 2026–27 Contribution Analysis view for Boston (through Dec. 8, 2026), several offensive and defensive factor contributions look surprising relative to Boston's current-season league rankings:

- **Ball Handling** shows a **`-1.76`** net-rating drag, even though Boston ranks **17th** at **84.5%** vs. the 2026–27 league average of **84.8%** (only `-0.3` points below average).
- **Opp Ball Handling** shows **`+3.43`**, even though Boston forces **16.9%** opponent TOV% vs. the 2026–27 league average of **15.2%** (`+1.7` points better than average).
- **Off Rebounding** shows **`+3.10`** (`#6` at 29.7% vs. 27.3% league avg) while **Opp Off Rebounding** shows **`-2.28`** (`#19` at 28.1% vs. 27.3% league avg).

Why can a team that is barely below league average in Ball Handling (`-0.3`) and Opponent Offensive Rebounding (`+0.8`) receive `-1.76` and `-2.28` penalties?

---

## 2. Root Cause: Coupled Windows for $\beta$ and $\mu$

In the Eight-Factor decomposition, each Four-Factor differential is split into an offensive piece and a defensive piece around a reference baseline $\mu$:

$$\text{Offense}_k = \beta_k (X_{\text{team},k} - \mu_k), \qquad \text{Defense}_k = \beta_k (\mu_k - X_{\text{opp},k})$$

Notice that the model currently uses the **same rolling 7-season training window** (up to 7 prior seasons plus current-season games before each game date) for two completely different quantities:

1. **The regression slopes ($\beta_k$)** — how many points per 100 possessions a 1-percentage-point change in each factor is worth.
2. **The "league average" baseline ($\mu_k$)** — computed in `compute_league_averages()` in `backend/admin/generate_contributions.py` (line 507) over the entire 7-season `training_df`, then applied in `decompose_game()` (lines 571–599).

`compute_contribution_analysis()` in `backend/services/calculations.py` (lines 880–1062) then averages those stored per-game contributions directly without re-centering them to the selected season's league average (it currently discards `league_df` via `del league_df` at line 895). The same applies to `compute_league_top_contributors()` (line 1301).

### Why This Breaks When the League Environment Shifts

The regression slopes $\beta_k$ are very stable across seasons (`~1.49` for eFG%, `~1.18` for Ball Handling, `~0.55` for OREB%, `~0.25` for FT Rate), so a 7-season window is ideal for low-variance slope estimation.

League averages $\mu_k$, however, **drift substantially across eras and rule/style shifts**. In 2026–27 (through Dec. 8), both league turnover rates and offensive rebound rates jumped well above the 2019–26 training window:

- **Ball Handling:** 7-year training avg = **86.0%** vs. 2026–27 avg = **84.8%** (`-1.16` pt shift)
- **OREB%:** 7-year training avg = **23.8%** vs. 2026–27 avg = **27.1%** (`+3.23` pt shift)
- **FT Rate:** 7-year training avg = **20.1%** vs. 2026–27 avg = **21.5%** (`+1.42` pt shift)
- **eFG%:** 7-year training avg = **54.0%** vs. 2026–27 avg = **53.7%** (`-0.32` pt shift)

Any shift $\Delta\mu_k = \mu_{\text{season},k} - \mu_{\text{7yr},k}$ moves **every team's** offensive contribution by $+\beta_k \Delta\mu_k$ and defensive contribution by $-\beta_k \Delta\mu_k$:

- **Net pair is completely unaffected:** $(X_{\text{team}} - \mu) + (\mu - X_{\text{opp}}) = X_{\text{team}} - X_{\text{opp}}$. Predicted Net Rating and Error are invariant to $\mu$.
- **Offense vs. defense split is distorted:** Every team in 2026–27 looks artificially weak at offensive Ball Handling (`-1.36 pts/100` shift) and defensive rebounding (`-1.79 pts/100` shift), and artificially strong at forcing turnovers (`+1.36`) and offensive rebounding (`+1.79`).

### Quantified Impact on 2026–27 Boston (24 Games)

| Factor | 7-Yr Baseline (Current CA) | 2026–27 Avg Baseline | Net Pair (Unchanged) | 7-Yr Avg → 2026–27 Avg |
| :--- | :---: | :---: | :---: | :---: |
| Opp Shooting | +5.44 | +4.90 | +5.38 (with Shooting) | 54.0% → 53.7% |
| Opp Ball Handling | +3.43 | +2.08 | +1.67 (with BH) | 86.0% → 84.8% |
| Off Rebounding | +3.10 | +1.31 | +0.82 (with Opp OREB) | 23.8% → 27.1% |
| Shooting | -0.06 | +0.47 | +5.38 | 54.0% → 53.7% |
| Opp Free Throws | -0.22 | +0.16 | -0.62 (with FT) | 20.1% → 21.5% |
| Free Throws | -0.40 | -0.76 | -0.62 | 20.1% → 21.5% |
| Ball Handling | -1.76 | -0.42 | +1.67 | 86.0% → 84.8% |
| Opp Off Rebounding | -2.28 | -0.49 | +0.82 | 23.8% → 27.1% |

Under the 2026–27 league-average baseline, every number matches Boston's actual league standing: 17th in Ball Handling (`-0.42`), 19th in Opp OREB% (`-0.49`), 5th in Opp TOV% (`+2.08`), 6th in OREB% (`+1.31`), and 3rd in DEF eFG% (`+4.90`).

*(Note: This issue also affects historical seasons during multi-year secular trends—such as 2016–2024, when eFG% and OREB% climbed steadily each season, causing a 7-year trailing baseline to lag the active season's scoring environment.)*

---

## 3. Why Not Use Rankings Only?

Rankings are valuable **companion metadata**, but replacing contributions with rankings alone sacrifices the core strengths of the Extra Pass Analytics model:

1. **Loss of cross-factor scale:** Ranking 3rd in DEF eFG% (`+4.9 pts/100`) is worth nearly four times as much as ranking 6th in Off Rebounding (`+1.3 pts/100`). Rankings treat both as top-6 marks without showing how many points each is worth.
2. **Loss of within-factor magnitude:** Being 1st by 3.0 points above 2nd place looks identical to being 1st by 0.1 points.
3. **Loss of additivity:** Rankings cannot sum to a team's predicted Net Rating.

---

## 4. Recommended Solutions

The core principle is to **keep the 7-season training window for $\beta_k$ (the slopes)** and **decouple $\mu_k$ (the baseline)** so each factor is evaluated against its own season's league environment.

### Option A (Quickest, High-Impact): Re-Center Contribution Analysis (CA) On Request

**Where:** `backend/services/calculations.py` (`compute_contribution_analysis`, `compute_league_top_contributors`)  
**Requires JSON regeneration?** **No.**

1. Use the `league_df` already passed into `compute_contribution_analysis()` (and the existing `_compute_league_period_averages()` helper at line 1178, filtered to the same date range / `exclude_playoffs` scope).
2. For each game snapshot (or over the aggregated period), re-center each factor using the game's stored $\beta_k$ (`model.coefficients[factor] / 100`) and the difference between the selected period's league average $\mu_{\text{period},k}$ and the game's stored 7-year average $\mu_{\text{7yr},k}$:
   - $\text{Offense}'_k = \text{Offense}_k - \beta_k (\mu_{\text{period},k} - \mu_{\text{7yr},k})$
   - $\text{Defense}'_k = \text{Defense}_k + \beta_k (\mu_{\text{period},k} - \mu_{\text{7yr},k})$
3. Return `league_averages` as $\mu_{\text{period},k}$ so the displayed "vs. league avg" values match the re-centered bars.

**Properties:**
- Exact invariance: predicted Net Rating and Error do not change.
- Zero-sum across the league: averaging any of the 8 factors across all 30 teams for a season equals `0.0`.
- Works for both full seasons and arbitrary date ranges (e.g., "last 15 games" compared against league averages over those dates, or optionally always against full-season-to-date league averages—full-season-to-date is usually more stable for very short windows like "last 5 games").
- Applies cleanly to `compute_league_top_contributors()` as well, so the League Summary top-contributors leaderboard doesn't get dominated by whichever factors drifted most from 7 years ago.

### Option B (Pipeline-Level Fix for Game Analysis): Decouple $\mu_k$ in `generate_contributions.py`

**Where:** `backend/admin/generate_contributions.py` (`compute_league_averages`, `decompose_game`)  
**Requires JSON regeneration?** **Yes** (for affected seasons, or all seasons if changing historical GA behavior).

Keep the 7-season window for fitting the regression coefficients $\beta_k$, but compute the decomposition baseline $\mu_k$ from the **current season**:

- **Live / out-of-sample mode (current season games):** Use empirical-Bayes shrinkage blending current-season-to-date games (before `game_date`) with the **immediately preceding season** (not 7 years ago):
  $$\mu_k = \frac{n \cdot \bar{X}_{\text{current-to-date},k} + m \cdot \bar{X}_{\text{prior-season},k}}{n + m}$$
  where $n$ is the number of team-games played so far this season and $m \approx 200\text{–}300$ team-games (~10–15 days of league play).
  - On Opening Night ($n = 0$), $\mu_k$ equals last season's average (1 year old instead of 3.5 years old on average).
  - By 24 games per team ($n \approx 680$), current-season data carries ~70–80% of the weight, closely tracking real-time rule/style changes while staying strictly out-of-sample.
- **Completed seasons (optional):** Once a season is complete, either keep the out-of-sample trailing-shrunk $\mu_k$ (for consistency with live GA) or use the completed season's league average for retrospective CA (Option A handles this automatically even if GA stays strictly out-of-sample).
- **Percentiles (`efg_p10`, ..., `ft_rate_p90`):** Note that `model.league_averages` also stores 7-year quintile/decile cutoffs used for LLM game interpretation (`_resolve_quintile_thresholds` in `backend/routers/api.py`). Decoupling $\mu_k$ from the percentile window (or also updating percentiles to a shorter 1–2 season window) avoids telling the LLM that a league-average 2026–27 OREB% game is "top-quintile rebounding."

### Option C (UI Enhancement): Pair Contribution Bars with Season Rank & League Avg

**Where:** `frontend/` Contribution Analysis view

Alongside each of the 8 factor bars, display:
- Team value (e.g., `84.5%`)
- Current-season league average (e.g., `84.8%`)
- Current-season league rank (e.g., `#17`)
- Net Rating contribution (e.g., `-0.42`)

Showing both the **rank** and the **point contribution** makes every chart self-verifying: readers immediately see both where a team stands relative to peers and how much that factor actually moves Net Rating.

---

## 5. Suggested Rollout Order

1. **Start with Option A** (re-center CA and League Top Contributors to current-season league averages in `backend/services/calculations.py`). It is low-risk, requires no data pipeline rebuild, keeps Net Rating predictions identical, and immediately eliminates the confusing `-1.76` / `-2.28` artifacts on the CA page.
2. **Add Option C** (show current-season league rank and season average next to each CA bar) as a lightweight frontend enhancement.
3. **Evaluate Option B** when next regenerating contribution JSONs—decoupling $\beta_k$ (7-season window) from $\mu_k$ (current-season-to-date shrunk toward the prior season) so single-game GA decompositions and LLM interpretations also stay calibrated to the active season's scoring environment.
