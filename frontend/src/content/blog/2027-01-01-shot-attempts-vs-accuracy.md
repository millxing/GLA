---
title: "Where NBA Teams Gain and Lose Points: Shot Attempts vs. Accuracy"
date: 2027-01-01
label: Statistical Analysis
tags: shooting, point-differential, three-pointers, reddit
visible: true
---

[Read the original Reddit post](https://www.reddit.com/r/nbadiscussion/comments/1yyzcr3/where_nba_teams_gain_and_lose_points_shot/).

RosterLabs posted a [cool graphic](https://x.com/JLev2212/status/2138037184997236756) showing each team's point differential in three categories — 2-point FGs, 3-point FGs and FTs.

My initial reaction was that it should be expressed in points per 100 possessions to account for differences in pace and the number of games played.

Then I thought it would be interesting to break down each category into offense and defense relative to league average, giving us six categories. The Pelicans have the worst 3-point differential in the league. Is that because they make the fewest 3s or give up the most? An offense/defense split answers questions like this.

Then I thought, why not break down each of those six categories into attempts and accuracy, giving us 12 categories?

Here's an [interactive table](/shot-attempts.html) with the data through Dec. 31. You can sort by any column and toggle between points relative to league average and actual stats. For current numbers, see the [version that updates daily](/league-summary?season=2026-27&scope=all&range=season&view=attempts_accuracy).

![Table of all 30 NBA teams showing points per 100 possessions gained or lost from attempts and accuracy on 2s, 3s and free throws, on offense and defense, compared with league average.](/images/shot-attempts-vs-accuracy-20261231.png)

## A few observations

**#1. Boston is at both extremes when it comes to 3-pointers.** The Celtics attempt the most 3s (45.4 per 100 possessions) and gain the most points from 3-point accuracy. Their opponents also attempt the most 3s (42.5 per 100 possessions) but shoot the lowest percentage (33.0%).

**#2. The Spurs allow the second-most 2-point attempts but defend them the best.** Opponents attempt 54.1 per 100 possessions but make only 49.2% of them. This surprised me at first because I expected teams to take fewer 2s against Wemby. But if you look at shot distance, opponents take more 2s from at least 8 feet away against San Antonio than against any other team.

**#3. Toronto wins the shot count and wastes it.** The Raptors attempt 8.8 more field goals per 100 possessions than their opponents, by far the biggest advantage in the league. But they shoot below league average on 2s, 3s and FTs, while their opponents shoot above league average in all three categories.

**#4. Accuracy is much more closely correlated with net rating than attempts are.** Across the 30 teams, the combined contribution from 2-point and 3-point accuracy on both ends has a correlation of 0.85 with net rating, compared with 0.31 for attempts. Individually, none of the four attempts columns has a correlation higher than 0.15.

**#5. OKC lives on 2-point attempts.** The Thunder attempt the most 2s in the league and allow the fourth-fewest 2s.

**#6. The five biggest statistical outliers** (measured in standard deviations from the mean for each column) are Minnesota's poor FT shooting, the scarcity of 2-point attempts against Boston, New Orleans' high FT attempt rate, Miami's opponents' hot 3-point shooting and Sacramento's dismal overall offense.

There's a lot more to dig into here. I'm curious what stands out to others.

**Sources:** NBA API game logs, advanced box scores and play-by-play data for the 2026-27 regular season, covering games through December 31, 2026.
