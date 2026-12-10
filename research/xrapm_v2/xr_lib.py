"""Experimental xRAPM library (scratch). Units: points per 100 TEAM possessions (standard RAPM scale)."""
from __future__ import annotations
import numpy as np, pandas as pd, scipy.sparse as sp, os

S = "/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad"
XR3 = os.environ.get("XR3", "0") == "1"
R = f"{S}/xr3/intermediate" if XR3 else f"{S}/xr/intermediate"
BIOS = "/Users/robschoen/Data/NBA_Data/player_bios/player_bios_all_time.csv"


def season_str(y):
    return f"{y}-{(y + 1) % 100:02d}"


def season_year(s):
    return int(s[:4])


# ----------------------------------------------------------------- loading
class Data:
    def __init__(self, seasons, v2=True, wmode="poss"):
        self.seasons = list(seasons)
        self.stints, self.box, self.games = {}, {}, {}
        ids = set()
        for s in self.seasons:
            if v2:
                if XR3:
                    # repaired pipeline: scoreboard points and official-scaled possessions already in stints
                    st = pd.read_parquet(f"{R}/stints/regular/{s}.parquet")
                    gp = (st.groupby("game_id").home_possessions.sum() + st.groupby("game_id").away_possessions.sum()) / 2.0
                    gs = st.groupby("game_id").duration_seconds.sum()
                    st["tp_poss"] = (st.home_possessions + st.away_possessions) / 2.0
                    st["tp_time"] = st.duration_seconds * st.game_id.map(gp) / st.game_id.map(gs)
                    ok = st.get("scoring_valid", pd.Series(True, index=st.index)).astype(bool)
                    st = st[st.valid_lineup.astype(bool) & ok].copy()
                    st["tp"] = st["tp_poss"] if wmode == "poss" else st["tp_time"]
                else:
                    st = pd.read_parquet(f"{R}/stints_v2/regular/{s}.parquet")
                    st = st[st.valid_lineup.astype(bool)].copy()
                    st["points_home"], st["points_away"] = st["ph2"], st["pa2"]
                    st["tp"] = st["tp_poss"] if wmode == "poss" else st["tp_time"]
            else:
                st = pd.read_parquet(f"{R}/stints/regular/{s}.parquet")
                st = st[st.valid_lineup.astype(bool)].copy()
                st["tp"] = (st.home_possessions + st.away_possessions) / 2.0
            st = st[st.tp > 0].reset_index(drop=True)
            self.stints[s] = st
            b = pd.read_parquet(f"{R}/box_player_game/regular/{s}.parquet")
            self.box[s] = b
            self.games[s] = pd.read_parquet(f"{R}/games/regular/{s}.parquet")
            ids |= set(b.player_id.astype(int))
            for col in ("home_players", "away_players"):
                ids |= set(int(v) for arr in st[col] for v in arr)
        self.pids = np.array(sorted(ids))
        self.pidx = {int(p): i for i, p in enumerate(self.pids)}
        self.P = len(self.pids)
        bios = pd.read_csv(BIOS)
        bios = bios.rename(columns={"person_id": "player_id"}).set_index("player_id")
        bios["birth"] = pd.to_datetime(bios["birthdate"], errors="coerce", format="mixed")
        self.bios = bios.reindex(self.pids)

    def stint_arrays(self, s, df=None):
        st = self.stints[s] if df is None else df
        h = np.vstack(list(st.home_players)).astype(int)
        a = np.vstack(list(st.away_players)).astype(int)
        n = len(st)
        hi = np.searchsorted(self.pids, h)
        ai = np.searchsorted(self.pids, a)
        rows = np.repeat(np.arange(n), 5)
        X = sp.csr_matrix((np.ones(n * 5), (rows, hi.ravel())), shape=(n, self.P)) - sp.csr_matrix(
            (np.ones(n * 5), (rows, ai.ravel())), shape=(n, self.P)
        )
        y = (st.points_home.values - st.points_away.values) * 100.0 / st.tp.values
        return X.tocsr(), y.astype(float), st.tp.values.astype(float)


# ----------------------------------------------------------------- features
STATS = ["points", "fga", "fta", "fg3a", "ast", "tov", "orb", "drb", "stl", "blk", "pf"]
FEATS = (["mpg", "logmin", "start"] + [f"{x}36" for x in STATS] + ["ts", "fg3rate", "ftrate"]
         + ["age", "age2", "height", "weight", "nobio", "noprev"])
NL = os.environ.get("NL", "0") == "1"
NLF = ["mpg2", "agempg", "h_blk", "h_drb", "h_ast", "h_fg3a", "h_stl", "ts_usg", "ast_tov", "pts_ts", "start_mpg"]
if NL:
    FEATS = FEATS + NLF
K = len(FEATS)


def box_features(box: pd.DataFrame, k_min=250.0):
    """Shrunk, within-league z-scored box features per player from a box-score subset (one season)."""
    d = box.copy()
    d["player_id"] = d.player_id.astype(int)
    agg = d.groupby("player_id").agg(
        min=("minutes", "sum"), g=("game_id", "nunique"), starts=("starter_flag", "mean"),
        **{x: (x, "sum") for x in STATS + ["fgm"] if x in d.columns},
    )
    M = agg["min"].clip(lower=1.0)
    out = pd.DataFrame(index=agg.index)
    out["mpg"] = agg["min"] / agg.g
    out["logmin"] = np.log1p(agg["min"])
    out["_min"] = agg["min"]
    out["start"] = agg.starts
    tot_min = agg["min"].sum()
    for x in STATS:
        lg = agg[x].sum() / tot_min
        out[f"{x}36"] = 36.0 * (agg[x] + k_min * lg) / (agg["min"] + k_min)
    att = agg.fga + 0.44 * agg.fta
    lg_ts = agg.points.sum() / (2 * att.sum())
    out["ts"] = (agg.points + 2 * 150 * lg_ts) / (2 * (att + 150))
    lg3 = agg.fg3a.sum() / agg.fga.sum()
    out["fg3rate"] = (agg.fg3a + 100 * lg3) / (agg.fga + 100)
    lgft = agg.fta.sum() / agg.fga.sum()
    out["ftrate"] = (agg.fta + 100 * lgft) / (agg.fga + 100)
    # z-score using minutes-weighted mean/sd among players with >=300 minutes
    ref = agg["min"] >= 300
    w = agg["min"][ref]
    for c in [c for c in out.columns if not c.startswith("_")]:
        mu = np.average(out[c][ref], weights=w)
        sd = np.sqrt(np.average((out[c][ref] - mu) ** 2, weights=w))
        out[c] = ((out[c] - mu) / (sd if sd > 1e-9 else 1.0)).clip(-4, 4)
    return out


def feature_matrix(data: Data, season: str, box_feats: pd.DataFrame | None):
    """P x K dense feature matrix for `season` stints. box_feats: box-derived z table (any season) or None."""
    P = data.P
    Z = np.zeros((P, K))
    col = {c: i for i, c in enumerate(FEATS)}
    yr = season_year(season)
    mid = pd.Timestamp(f"{yr + 1}-01-01")
    age = ((mid - data.bios["birth"]).dt.days / 365.25).values
    height = data.bios["height_inches"].values.astype(float)
    weight = data.bios["weight_lbs"].values.astype(float)
    nobio = ~(np.isfinite(age) & np.isfinite(height) & np.isfinite(weight))
    Z[:, col["nobio"]] = nobio.astype(float)
    for name, v, mu, sd in (("age", age, 27.0, 4.0), ("height", height, 79.0, 3.5), ("weight", weight, 215.0, 25.0)):
        z = np.where(np.isfinite(v), (v - mu) / sd, 0.0)
        Z[:, col[name]] = z
    Z[:, col["age2"]] = Z[:, col["age"]] ** 2 - 1.0
    has = np.zeros(P, dtype=bool)
    if box_feats is not None:
        idx = np.array([data.pidx.get(int(p), -1) for p in box_feats.index])
        ok = idx >= 0
        for c in box_feats.columns:
            if c.startswith("_"): continue
            Z[idx[ok], col[c]] = box_feats[c].values[ok]
        has[idx[ok]] = True
    Z[:, col["noprev"]] = (~has).astype(float)
    if NL:
        c = lambda n: Z[:, col[n]]
        usg = c("fga36") + 0.44 * c("fta36") + c("tov36")
        Z[:, col["mpg2"]] = c("mpg") ** 2 - 1.0
        Z[:, col["agempg"]] = c("age") * c("mpg")
        Z[:, col["h_blk"]] = c("height") * c("blk36")
        Z[:, col["h_drb"]] = c("height") * c("drb36")
        Z[:, col["h_ast"]] = c("height") * c("ast36")
        Z[:, col["h_fg3a"]] = c("height") * c("fg3a36")
        Z[:, col["h_stl"]] = c("height") * c("stl36")
        Z[:, col["ts_usg"]] = c("ts") * usg
        Z[:, col["ast_tov"]] = c("ast36") * c("tov36")
        Z[:, col["pts_ts"]] = c("points36") * c("ts")
        Z[:, col["start_mpg"]] = c("start") * c("mpg")
        Z = np.clip(Z, -12, 12)
    return Z


# ----------------------------------------------------------------- Gram / fitting
class SeasonGram:
    """Sufficient statistics for design D=[XZ | 1 | X] for one season's stints."""

    def __init__(self, data: Data, season: str, Z: np.ndarray, stint_df=None, gt_weight=1.0):
        X, y, w = data.stint_arrays(season, stint_df)
        st = data.stints[season] if stint_df is None else stint_df
        if gt_weight != 1.0:
            w = np.where(st.garbage_time_flag.values, w * gt_weight, w)
        XZ = sp.csr_matrix(X @ Z)
        one = sp.csr_matrix(np.ones((X.shape[0], 1)))
        D = sp.hstack([XZ, one, X], format="csr")
        Wd = sp.diags(w)
        self.G = (D.T @ Wd @ D).tocsr()
        self.b = np.asarray(D.T @ (w * y)).ravel()
        self.yy = float((w * y * y).sum())
        self.sw = float(w.sum())
        self.season = season


def combine(grams, weights):
    G = sum(g.G * wt for g, wt in zip(grams, weights))
    b = sum(g.b * wt for g, wt in zip(grams, weights))
    return G.tocsr(), b


def solve(G, b, P, lam, use_feats=True, prior=None, feat_ridge=1.0, lam_vec=None):
    """Solve for theta=[gamma(K), home(1), u(P)] with ridge on u only (towards 0), optional extra prior offset on u
    (prior given as full-length vector u0: penalty lam*|u-u0|^2 handled by shift).
    Returns theta_full (K+1+P)."""
    pl = np.arange(K + 1, K + 1 + P)
    diag = G.diagonal()
    active = pl[diag[pl] > 0]
    keep = (np.arange(K + 1) if use_feats else np.array([K]))
    I = np.concatenate([keep, active])
    M = G[I][:, I].toarray()
    rhs = b[I].copy()
    n0 = len(keep)
    lv = np.full(len(active), lam) if lam_vec is None else lam_vec[active - (K + 1)]
    M[np.arange(n0, len(I)), np.arange(n0, len(I))] += lv
    M[np.arange(len(keep)), np.arange(len(keep))] += (feat_ridge if use_feats else 1e-6)
    sol = np.linalg.solve(M, rhs)
    theta = np.zeros(K + 1 + P)
    theta[I] = sol
    return theta


def predict_design(data, season, Z, theta, stint_df=None):
    X, y, w = data.stint_arrays(season, stint_df)
    XZ = X @ Z
    pred = XZ @ theta[:K] + theta[K] + X @ theta[K + 1:]
    return pred, y, w


def season_loss(pred, y, w, game_ids):
    """Return dict with overall weighted MSE and per-game loss sums for paired comparisons."""
    r2 = w * (y - pred) ** 2
    df = pd.DataFrame({"g": game_ids, "l": r2, "w": w})
    pg = df.groupby("g").agg(l=("l", "sum"), w=("w", "sum"))
    return pg


def blend_box_feats(f1, f2, decay2=0.6):
    """Minutes-weighted blend of two per-season z tables (f1 most recent)."""
    if f2 is None: return f1
    if f1 is None: return f2
    idx = f1.index.union(f2.index)
    a, b = f1.reindex(idx), f2.reindex(idx)
    m1 = a["_min"].fillna(0).values; m2 = decay2 * b["_min"].fillna(0).values
    cols = [c for c in f1.columns if not c.startswith("_")]
    w1 = (m1 / np.maximum(m1 + m2, 1e-9))[:, None]
    out = a[cols].fillna(0).values * w1 + b[cols].fillna(0).values * (1 - w1)
    res = pd.DataFrame(out, index=idx, columns=cols)
    res["_min"] = m1 + m2
    return res
