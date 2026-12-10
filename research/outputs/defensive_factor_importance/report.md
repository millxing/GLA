# Importance of the four factors for defensive rating

Script: `research/defensive_factor_importance.py`
Run date: 2026-12-02
Data: regular seasons 2000-01 to 2025-26 (NBA Cup semifinals included). 62,508 team-game rows. 776 team-seasons. The 2026-27 season is not included because it is in progress.

All four factors are the opponent's values against the defense. A higher value is always worse for the defense. "BH%" is the opponent's ball handling, so a defense that forces turnovers has a low opponent BH%.

## Result

1. Opponent eFG% is the most important factor in each of the three tests.
2. Opponent FT rate is the least important factor in each of the three tests.
3. Opponent BH% and opponent OREB% are near each other. Their order changes with the measure.
4. Interaction effects are too small to matter.
5. The four factors have almost the same persistence. Thus the predictive answer is almost the same as the explanatory answer.

| Factor | Full season, team against team | One game | First half predicts second half |
|---|---|---|---|
| Opp eFG% | 63% (61 to 66) | 72% | 55% (47 to 64) |
| Opp BH% | 15% (12 to 17) | 14% | 15% (10 to 21) |
| Opp OREB% | 18% (16 to 21) | 10% | 28% (20 to 35) |
| Opp FT rate | 4% (3 to 5) | 4% | 2% (1 to 5) |

Values are the share of the explained variation in defensive rating (Shapley/LMG split). Values in parentheses are 95% bootstrap ranges.

## Step 2: the arithmetic check

`Points = FGA x (2 x eFG% + FT rate)` is exact in the data. The largest error is 0.0000000000001 points per 100.

| Level | Model | R-squared | Typical error (pts per 100) |
|---|---|---|---|
| Team-season | Linear, 4 factors | 0.982 | 0.39 |
| Team-season | Linear + 2 interaction terms | 0.982 | 0.38 |
| Team-season | Arithmetic formula (2 fitted numbers) | 0.981 | 0.40 |
| Game | Linear, 4 factors | 0.934 | 2.89 |
| Game | Linear + 2 interaction terms | 0.936 | 2.85 |
| Game | Arithmetic formula (2 fitted numbers) | 0.937 | 2.81 |

The linear model is as good as the formula. This is the first evidence that interactions are small.

## Step 3: full season, team against team

| Factor | Points per 100 for 1 point of the factor | Spread between teams (SD) | Points per 100 for 1 SD | Share |
|---|---|---|---|---|
| Opp eFG% | 1.44 | 1.50 | 2.16 | 63% |
| Opp BH% | 1.18 | 1.14 | 1.34 | 15% |
| Opp OREB% | 0.54 | 1.62 | 0.88 | 18% |
| Opp FT rate | 0.27 | 2.18 | 0.59 | 4% |

The spread of team-season defensive rating is 2.90 points per 100.

**Why BH% and OREB% change order.** One SD of BH% is worth more points (1.34) than one SD of OREB% (0.88). But OREB% has the larger share. The cause is correlation between the factors:

- Opp OREB% and opp eFG% have a correlation of +0.42. Teams that defend shots well also rebound well. The Shapley split gives OREB% some credit for this.
- Opp BH% has a correlation of -0.35 with opp FT rate and -0.24 with opp OREB%. Defenses that force turnovers also foul more and give up more offensive rebounds. This decreases the share of BH%.

Use "points per 100 for 1 SD" for the effect of the factor alone. Use the share for the factor together with the things that go with it.

**By era.** The order is stable.

| Factor | 2000-01 to 2008-09 | 2009-10 to 2016-17 | 2017-18 to 2025-26 |
|---|---|---|---|
| Opp eFG% | 60% | 66% | 65% |
| Opp BH% | 14% | 13% | 16% |
| Opp OREB% | 22% | 16% | 17% |
| Opp FT rate | 4% | 5% | 3% |

## Step 4: one game

Only 7% of the game-to-game variation in defensive rating is between teams. The other 93% is variation within a team from night to night.

The spread of single-game defensive rating is 10.9 points per 100. The values below are after the opponent's usual offense is subtracted.

| Factor | Points per 100 for 1 SD | Share |
|---|---|---|
| Opp eFG% | 9.19 | 72% |
| Opp BH% | 4.50 | 14% |
| Opp OREB% | 3.96 | 10% |
| Opp FT rate | 2.21 | 4% |

The opponent adjustment and the within-team version change each share by less than 1 point.

## Step 5: persistence

| Measure | Odd games vs even games | Full-season reliability | Year to year |
|---|---|---|---|
| Opp eFG% | 0.69 | 0.81 | 0.54 |
| Opp BH% | 0.78 | 0.88 | 0.48 |
| Opp OREB% | 0.61 | 0.76 | 0.45 |
| Opp FT rate | 0.73 | 0.84 | 0.57 |
| Defensive rating | 0.75 | 0.86 | 0.56 |

All four factors are between 0.76 and 0.88 for full-season reliability. No factor is mostly noise at the season level.

**First half predicts second half** (leave-one-season-out test):

- Four first-half factors: R-squared 0.424.
- First-half defensive rating only: R-squared 0.399.

The division into four factors adds only a small quantity of predictive power.

## Interactions

Each team-season's formula value was divided between the four factors with Shapley values. Each interaction effect was divided equally between the factors involved.

- Spread of all interaction effects together: 0.06 points per 100 (season level). The spread of defensive rating is 2.90.
- The linear contribution and the Shapley contribution have a correlation of 0.999 or more for each factor.

## Verified facts and assumptions

Verified:
- OKC 2024-25 factors were calculated a second time directly from the CSV files. They agree with the script output.
- The regression results were checked against a second calculation method. They agree to 15 decimal places. The numpy overflow warnings on Apple Silicon are false.
- A first run had an error in the season OREB% calculation. It was found from an impossible correlation and corrected before these results.

Assumptions and limits:
- Opponent FT rate uses FTM, as in the GLA framework. Thus it includes opponent free throw accuracy, which the defense does not control.
- Year-to-year correlation includes roster and coach changes.
- The first-half and second-half values are not adjusted for schedule strength.
- Home and road are not separated.
- Opponent eFG% is not divided into 2P%, 3P% and 3PA rate. This is the most useful next step.

## Output files

- `season_level_importance.csv`, `season_level_importance_by_era.csv`, `season_level_importance_rolling5.csv`
- `season_level_correlations.csv`
- `game_level_importance.csv`
- `persistence.csv`, `predictive_importance.csv`, `carried_forward.csv`
- `model_comparison.csv`, `interaction_check.csv`
- `team_season_defense.csv` (one row per team-season)
- `summary.json`
