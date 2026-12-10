"""Compare the staging rebuild with the live NBA_Data files. Writes REPORT.md and compare.json in --root."""
import argparse, json, math, os
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/Users/robschoen/gla_rebuild")
args = ap.parse_args()
ROOT = Path(args.root)
STAGE = ROOT / "NBA_Data_stage"
REPO = Path(os.getenv("NBA_DATA_REPO_DIR", "/Users/robschoen/Data/NBA_Data"))
status = json.loads((ROOT / "status.json").read_text())
SCOPES = ["garbage_filtered", "clutch", "q1", "q2", "q3", "q4", "ot", "h1", "h2"]
out = {"states": [], "situational": [], "additivity": [], "contributions": []}


def zid(s):
    return s.astype(str).str.zfill(10)


# ---- game states + timeline metrics
for phase, seasons in (("regular", status["regular"]), ("playoffs", status["playoffs"])):
    for season in seasons:
        rel = Path("PBPdata/game_states") / phase / season
        r = {"phase": phase, "season": season}
        try:
            o = pq.read_table(REPO / rel / f"_states_{season}_{phase}.parquet", columns=["game_id", "validation_match"]).to_pandas()
            n = pq.read_table(STAGE / rel / f"_states_{season}_{phase}.parquet", columns=["game_id", "validation_match"]).to_pandas()
            r.update(games_old=len(o), games_new=len(n), same_game_set=set(o.game_id) == set(n.game_id),
                     match_old=int(o.validation_match.sum()), match_new=int(n.validation_match.sum()))
            mo = {g["game_id"]: g for g in json.loads((REPO / rel / f"_timeline_metrics_{season}_{phase}.json").read_text())["games"]}
            mn = {g["game_id"]: g for g in json.loads((STAGE / rel / f"_timeline_metrics_{season}_{phase}.json").read_text())["games"]}
            r["timeline_games_changed"] = sum(1 for g in mn if g in mo and mn[g] != mo[g])
            r["final_score_changed"] = sum(1 for g in mn if g in mo and (mn[g]["home_score"], mn[g]["road_score"]) != (mo[g]["home_score"], mo[g]["road_score"]))
        except Exception as exc:
            r["error"] = str(exc)
        out["states"].append(r)


# ---- situational CSVs
def load_csv(base, kind, scope, season):
    p = base / kind / f"{kind}_{scope}_{season}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"game_id": str}, low_memory=False)
    d["game_id"] = zid(d.game_id)
    return d.drop_duplicates("game_id").set_index("game_id").sort_index()


for season in status["downstream"]:
    for kind in ("team_game_logs", "box_score_advanced"):
        for scope in SCOPES:
            r = {"season": season, "file": kind, "scope": scope}
            o, n = load_csv(REPO, kind, scope, season), load_csv(STAGE, kind, scope, season)
            if o is None or n is None:
                r["error"] = "missing file (old or new)"
                out["situational"].append(r)
                continue
            common = o.index.intersection(n.index)
            num = [c for c in n.columns if c in o.columns and pd.api.types.is_numeric_dtype(n[c])
                   and pd.api.types.is_numeric_dtype(o[c]) and not pd.api.types.is_bool_dtype(n[c]) and not pd.api.types.is_bool_dtype(o[c])]
            d = (o.loc[common, num].astype(float) - n.loc[common, num].astype(float)).abs().fillna(0)
            r.update(rows_old=len(o), rows_new=len(n), added=len(n.index.difference(o.index)),
                     removed=len(o.index.difference(n.index)), changed=int(d.gt(1e-9).any(axis=1).sum()))
            out["situational"].append(r)
    # quarters must add up to the full game
    p = REPO / "team_game_logs" / f"team_game_logs_{season}.csv"
    if p.exists():
        full = pd.read_csv(p, dtype={"game_id": str}, low_memory=False)
        full["game_id"] = zid(full.game_id)
        full = full.drop_duplicates("game_id").set_index("game_id")
        cols = ["pts_home", "pts_road", "fga_home", "fga_road", "tov_home", "tov_road", "fta_home", "fta_road", "oreb_home", "oreb_road"]
        r = {"season": season}
        for label, base in (("old", REPO), ("new", STAGE)):
            tot = None
            for sc in ["q1", "q2", "q3", "q4", "ot"]:
                x = load_csv(base, "team_game_logs", sc, season)
                if x is None:
                    continue
                x = x[[c for c in cols if c in x.columns]]
                tot = x if tot is None else tot.add(x, fill_value=0)
            idx = tot.index.intersection(full.index)
            bad = (tot.loc[idx, tot.columns] - full.loc[idx, tot.columns]).abs().gt(0).any(axis=1)
            r[f"games_not_adding_up_{label}"] = int(bad.sum())
        out["additivity"].append(r)


# ---- contributions
def nums(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from nums(v)
    elif isinstance(x, list):
        for v in x:
            yield from nums(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)


def contribs(g):
    return [f["contribution"] for side in ("home", "road") for f in g.get("factors", {}).get(side, []) if isinstance(f.get("contribution"), (int, float))]


for season in status["downstream"]:
    for scope in ("garbage_filtered", "clutch"):
        rel = Path("contributions") / f"contributions_{scope}_{season}.json"
        r = {"season": season, "scope": scope}
        try:
            o = {g["game_id"]: g for g in json.loads((REPO / rel).read_text())["games"]}
            n = {g["game_id"]: g for g in json.loads((STAGE / rel).read_text())["games"]}
            changed, maxd = 0, 0.0
            for g in set(o) & set(n):
                a, b = contribs(o[g]), contribs(n[g])
                if len(a) != len(b):
                    changed += 1
                    continue
                d = max([abs(x - y) for x, y in zip(a, b)] or [0])
                if d > 1e-6:
                    changed += 1
                    maxd = max(maxd, d)
            r.update(games_old=len(o), games_new=len(n), added=len(set(n) - set(o)), removed=len(set(o) - set(n)),
                     changed=changed, max_abs_contribution_change=round(maxd, 2),
                     non_finite=sum(1 for g in n.values() for v in nums(g) if not math.isfinite(v)))
        except Exception as exc:
            r["error"] = str(exc)
        out["contributions"].append(r)

(ROOT / "compare.json").write_text(json.dumps(out, indent=1, default=str))


# ---- markdown report
def table(rows, cols):
    if not rows:
        return "(none)\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


steps = status.get("steps", [])
total_min = round(sum(s["seconds"] for s in steps) / 60)
md = [f"# Game-state rebuild report\n",
      f"Run: {status.get('started')} to {status.get('finished', '(running)')}, state: **{status.get('state')}**, step time {total_min} min.\n",
      "Staging folder: `" + str(STAGE) + "`. Nothing in NBA_Data was changed by this run.\n",
      "## Warnings\n", "\n".join(f"- {w}" for w in status.get("warnings", [])) or "(none)", "\n",
      "## Game states (validation_match = final state equals box score)\n",
      table(out["states"], ["phase", "season", "games_old", "games_new", "same_game_set", "match_old", "match_new",
                            "timeline_games_changed", "final_score_changed", "error"]),
      "## Quarters add up to full game (games that do NOT add up; lower is better)\n",
      table(out["additivity"], ["season", "games_not_adding_up_old", "games_not_adding_up_new"]),
      "## Contributions (garbage_filtered, clutch)\n",
      table(out["contributions"], ["season", "scope", "games_old", "games_new", "added", "removed", "changed",
                                   "max_abs_contribution_change", "non_finite", "error"]),
      "## Situational files (rows changed per file)\n",
      table([r for r in out["situational"] if r["file"] == "team_game_logs"],
            ["season", "scope", "rows_old", "rows_new", "added", "removed", "changed", "error"]),
      ]
(ROOT / "REPORT.md").write_text("\n".join(md))
print("wrote", ROOT / "REPORT.md")
