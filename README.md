# [EXTRA PASS ANALYTICS](https://www.nbaextrapass.xyz/)

## UNDERSTAND WHY TEAMS WIN
Factor decomposition for games and multi-game periods, league rankings, and trend analysis for all NBA seasons since 2000.<br>
Ad-free, open-source, non-commercial

## Game Analaysis
Factor contributions to rating differential <br>
Show game statistics with or without garbage-time included<br>
Game timelines identifying clutch-time and garbage-time<br>
Excitement and comeback rankings for every game<br>
AI-generated post-game analysis<br>
## League Summary
Sortable rankings across all major stat categories over any time period<br>
Show stats with or without garbage-time included<br>
Show stats during clutch-time<br>
Efficiency Landscape scatter plot for any selected period<br>
Top contributing factors to team performance over the period<br>
## Statistical Trends
Time-series views for key stats<br>
Context for hot and cold stretches<br>
Quick pivots between teams and metrics<br>
Click any game to jump straight to Game Analysis<br>
## Contribution Analysis
Eight-factor team profile at a glance<br>
Positive and negative contributions separated cleanly<br>
Top contributing factors with game-by-game mini charts<br>

## Data
GLA reads the versioned NBA data repo at [`millxing/NBA_Data`](https://github.com/millxing/NBA_Data), covering seasons from 2000-01 through the current season.

The database now includes a canonical all-time player biodata table:

- `player_bios/player_bios_all_time.csv`
- One row per NBA `person_id` found in GLA traditional player boxscores
- Includes birthdate, listed height, normalized `height_inches`, `weight_lbs`, source/status metadata, and GLA appearance metadata
- Joins to existing player-level files on `person_id`; backend helpers can also join from a `player_id` column
- Primary source is `nba_api` `CommonPlayerInfo`, with audited Basketball-Reference and manual fallback backfills for missing fields
- Remaining unresolved rows are retained for auditability and are anonymous/statless source boxscore artifacts

This project is licensed under the MIT License.
