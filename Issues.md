# Issues

## Problem #1: Inconsistent 2012-13 Date Format

### Problem
`NBA_Data/team_game_logs/team_game_logs_2012-13.csv` stores `game_date` values in `MM/DD/YY` format, for example `10/30/12`, while the matching `box_score_advanced_2012-13.csv` and `linescores_2012-13.csv` files use ISO format, for example `2012-10-30`.

This caused the playoff dominance research script to drop the 2012-13 season when it initially used strict ISO date parsing.

### Website Impact
The website does not appear to be broken right now. The backend currently uses pandas' flexible date parser in `backend/services/data_loader.py`, and local verification showed 2012-13 parses correctly with no blank dates.

The risk is future brittleness: if backend date parsing is changed to strict ISO parsing, 2012-13 could mis-sort, disappear from date-filtered views, or break League Summary, Trends, and Contribution Analysis date behavior.

### Recommended Fix
Normalize the source data in `NBA_Data` so `team_game_logs_2012-13.csv` uses ISO `YYYY-MM-DD` dates, matching the rest of the data files.

Also harden the backend by replacing the current implicit pandas date parsing with an explicit helper that accepts both known formats:

1. Try `YYYY-MM-DD`.
2. For remaining unparsed values, try `MM/DD/YY`.
3. Fail loudly or log a clear warning if any dates still cannot be parsed.

This keeps the website stable even if another historical file has the same issue.
