# Playoff Dominance Research Results

Dominance is defined as ranking #1 or better in trailing 20-game opponent-adjusted net rating on at least one regular-season game date.

## Sample

- Seasons loaded: 26
- Completed seasons in model sample: 25
- Playoff team-seasons in model sample: 400
- Incomplete seasons excluded from model fitting: 2025-26

## Outcome Summary

| group | teams | avg_win_pct | avg_best_window_adj_net | conference_finals_or_better_rate | finals_rate | champion_rate |
| --- | --- | --- | --- | --- | --- | --- |
| all_complete_playoff_teams | 400.000 | 0.611 | 8.052 | 0.250 | 0.125 | 0.062 |
| non_dominant | 235.000 | 0.571 | 6.058 | 0.157 | 0.064 | 0.017 |
| dominant_peak | 165.000 | 0.669 | 10.891 | 0.382 | 0.212 | 0.127 |
| <.550_non_dominant | 102.000 | 0.514 | 4.688 | 0.020 | 0.010 | 0.000 |
| <.550_dominant | 9.000 | 0.525 | 7.259 | 0.000 | 0.000 | 0.000 |
| .550-.599_non_dominant | 57.000 | 0.580 | 6.593 | 0.088 | 0.000 | 0.000 |
| .550-.599_dominant | 26.000 | 0.586 | 9.294 | 0.038 | 0.038 | 0.000 |
| .600-.649_non_dominant | 54.000 | 0.621 | 7.247 | 0.278 | 0.148 | 0.019 |
| .600-.649_dominant | 33.000 | 0.626 | 10.108 | 0.303 | 0.182 | 0.091 |
| .650+_non_dominant | 22.000 | 0.685 | 8.110 | 0.682 | 0.273 | 0.136 |
| .650+_dominant | 97.000 | 0.719 | 11.922 | 0.536 | 0.289 | 0.186 |

## Logistic Models

### Conference finals+ ~ dominant_peak + win_pct

- n: 400
- positive rate: 0.250
- AUC: 0.850
- log loss: 0.412

| feature | coefficient | odds ratio |
| --- | --- | --- |
| dominant_peak_numeric | -0.574 | 0.563 |
| win_pct_per_10_points | 2.068 | 7.912 |

### Conference finals+ ~ best_window_adj_net + win_pct

- n: 400
- positive rate: 0.250
- AUC: 0.848
- log loss: 0.416

| feature | coefficient | odds ratio |
| --- | --- | --- |
| best_window_adj_net_per_5 | 0.063 | 1.065 |
| win_pct_per_10_points | 1.785 | 5.962 |

## Matching Check

- Matched pairs: 163
- Unmatched dominant teams: 2
- Win-pct caliper: 0.025
- Average absolute win-pct gap: 0.004
- Median absolute win-pct gap: 0.000
- Maximum absolute win-pct gap: 0.024
- Dominant-team conference-finals-or-better rate: 0.374
- Control-team conference-finals-or-better rate: 0.337
- Rate difference: 0.037

## Validation

```json
{
  "completed_round_counts": {
    "2000-01": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2001-02": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2002-03": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2003-04": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2004-05": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2005-06": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2006-07": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2007-08": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2008-09": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2009-10": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2010-11": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2011-12": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2012-13": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2013-14": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2014-15": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2015-16": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2016-17": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2017-18": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2018-19": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2019-20": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2020-21": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2021-22": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2022-23": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2023-24": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    },
    "2024-25": {
      "1": 8,
      "2": 4,
      "3": 2,
      "4": 1
    }
  },
  "distinct_dominant_playoff_teams_by_season": {
    "2000-01": 8,
    "2001-02": 7,
    "2002-03": 5,
    "2003-04": 8,
    "2004-05": 4,
    "2005-06": 8,
    "2006-07": 4,
    "2007-08": 8,
    "2008-09": 7,
    "2009-10": 8,
    "2010-11": 7,
    "2011-12": 6,
    "2012-13": 6,
    "2013-14": 6,
    "2014-15": 7,
    "2015-16": 5,
    "2016-17": 4,
    "2017-18": 7,
    "2018-19": 12,
    "2019-20": 4,
    "2020-21": 9,
    "2021-22": 6,
    "2022-23": 6,
    "2023-24": 7,
    "2024-25": 6,
    "2025-26": 5
  },
  "dominant_without_window": [],
  "invalid_champion_counts": {},
  "invalid_completed_rounds": {},
  "invalid_qualified_dates": [],
  "invalid_qualified_dates_total": 0,
  "playoff_team_counts": {
    "2000-01": 16,
    "2001-02": 16,
    "2002-03": 16,
    "2003-04": 16,
    "2004-05": 16,
    "2005-06": 16,
    "2006-07": 16,
    "2007-08": 16,
    "2008-09": 16,
    "2009-10": 16,
    "2010-11": 16,
    "2011-12": 16,
    "2012-13": 16,
    "2013-14": 16,
    "2014-15": 16,
    "2015-16": 16,
    "2016-17": 16,
    "2017-18": 16,
    "2018-19": 16,
    "2019-20": 16,
    "2020-21": 16,
    "2021-22": 16,
    "2022-23": 16,
    "2023-24": 16,
    "2024-25": 16,
    "2025-26": 16
  },
  "unexpected_completed_playoff_counts": {}
}
```
