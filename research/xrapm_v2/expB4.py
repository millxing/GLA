"""Protocol B (ex-post / in-season): ratings for season T using T's own games + history; 5-fold held-out games within T."""
import sys, os, itertools, time, pickle, hashlib
sys.path.insert(0, "/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad")
from xr_lib import *
from multiprocessing import Pool

TAG = os.environ.get("TAG", "B"); WM = os.environ.get("WM", "time")
YEARS = list(range(2000, 2026)); SEAS = [season_str(y) for y in YEARS]
data = Data(SEAS, v2=True, wmode=WM)
OLD = os.environ.get('OLD','0')=='1'
dtr = Data(SEAS, v2=False) if OLD else data
bf = {s: box_features(data.box[s]) for s in SEAS}

def blend3(i, tabs):
    """tabs: dict season->table. Own season weight 1, previous 0.6, 0.36."""
    f = tabs.get(SEAS[i]) if i >= 0 else None
    f1 = tabs.get(SEAS[i - 1]) if i >= 1 else None
    f2 = tabs.get(SEAS[i - 2]) if i >= 2 else None
    return blend_box_feats(blend_box_feats(f, f1, 0.6), f2, 0.36)

Zown, grams = {}, {}
for i, s in enumerate(SEAS):
    Zown[s] = feature_matrix(data, s, blend3(i, bf))
    grams[s] = SeasonGram(dtr, s, Zown[s])

TARGETS = [season_str(y) for y in range(2004, 2026)]
WINDOWS = [1, 3, 5, 8]; DECAYS = [1.0, 0.8, 0.6]
LAMS = [500, 1000, 2000, 4000, 8000, 16000]
NF = 5

def fold_of(gid):
    return int(hashlib.md5(gid.encode()).hexdigest(), 16) % NF



def run_target(T):
    i = SEAS.index(T); yT = YEARS[i]
    st = dtr.stints[T]; box = data.box[T]
    folds = np.array([fold_of(g) for g in st.game_id.values]); bfold = np.array([fold_of(g) for g in box.game_id.values])
    A, PR, UU = [], [], []
    for k in range(NF):
        tr_df = st[folds != k].reset_index(drop=True); te_df = st[folds == k].reset_index(drop=True)
        tabs = dict(bf); tabs[T] = box_features(box[bfold != k])
        ZT = feature_matrix(data, T, blend3(i, tabs)); gT = SeasonGram(data, T, ZT, stint_df=tr_df)
        X, y, w = data.stint_arrays(T, te_df); XZ = X @ ZT
        _, inv = np.unique(te_df.game_id.values, return_inverse=True); ng = inv.max() + 1
        wins = [season_str(yT - j) for j in range(1, 8) if yT - j >= 2000]
        G, b = combine([gT] + [grams[s] for s in wins], [1.0] + [0.6 ** j for j in range(1, len(wins) + 1)])
        th = solve(G, b, data.P, 8000, use_feats=True, feat_ridge=1e5)
        home = th[K] * w / 100.0
        A.append(np.bincount(inv, weights=y * w / 100.0, minlength=ng) - np.bincount(inv, weights=home, minlength=ng))
        PR.append(np.bincount(inv, weights=(XZ @ th[:K]) * w / 100.0, minlength=ng))
        UU.append(np.bincount(inv, weights=(X @ th[K + 1:]) * w / 100.0, minlength=ng))
    return T, (np.concatenate(A), np.concatenate(PR), np.concatenate(UU))
if __name__ == "__main__":
    with Pool(12) as p: res = dict(p.map(run_target, TARGETS))
    for ph in ["dev", "test"]:
        sel = [T for T in TARGETS if (T <= "2014-15") == (ph == "dev")]
        a = np.concatenate([res[T][0] for T in sel]); pr = np.concatenate([res[T][1] for T in sel]); u = np.concatenate([res[T][2] for T in sel])
        Xm = np.column_stack([pr, u]); coef = np.linalg.lstsq(Xm, a, rcond=None)[0]
        print(ph, "actual margin regressed on [box-score part, player-effect part]: coefficients =", coef.round(3), "| sd of parts:", pr.std().round(2), u.std().round(2))
