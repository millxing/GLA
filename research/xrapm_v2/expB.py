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
    st = dtr.stints[T]; box = data.box[T]; st_te = data.stints[T]
    folds = np.array([fold_of(g) for g in st.game_id.values]); folds_te = np.array([fold_of(g) for g in st_te.game_id.values])
    bfold = np.array([fold_of(g) for g in box.game_id.values])
    res = {}
    for k in range(NF):
        tr_df = st[folds != k].reset_index(drop=True); te_df = st_te[folds_te == k].reset_index(drop=True)
        bT = box_features(box[bfold != k])
        tabs = dict(bf); tabs[T] = bT
        ZT = feature_matrix(data, T, blend3(i, tabs))
        gT = SeasonGram(dtr, T, ZT, stint_df=tr_df)
        X, y, w = data.stint_arrays(T, te_df); XZ = X @ ZT
        _, inv = np.unique(te_df.game_id.values, return_inverse=True); ng = inv.max() + 1
        actual = np.bincount(inv, weights=y * w / 100.0, minlength=ng)
        def score(th):
            pred = XZ @ th[:K] + th[K] + X @ th[K + 1:]
            gm = np.bincount(inv, weights=pred * w / 100.0, minlength=ng)
            return (actual - gm) ** 2
        for W, d in itertools.product(WINDOWS, DECAYS):
            if W == 1 and d != 1.0: continue
            wins = [season_str(yT - j) for j in range(1, W) if yT - j >= 2000]
            gl = [gT] + [grams[s] for s in wins]; wts = [1.0] + [d ** j for j in range(1, len(wins) + 1)]
            G, b = combine(gl, wts)
            res.setdefault(("intercept", W, d, 0), []).append(score(solve(G, b, data.P, 1e12, use_feats=False)))
            res.setdefault(("featonly", W, d, 0), []).append(score(solve(G, b, data.P, 1e12, use_feats=True, feat_ridge=300.0)))
            for lam in LAMS:
                res.setdefault(("rapm", W, d, lam), []).append(score(solve(G, b, data.P, lam, use_feats=False)))
                res.setdefault(("mixed", W, d, lam), []).append(score(solve(G, b, data.P, lam, use_feats=True, feat_ridge=300.0)))
    return T, {k: np.concatenate(v) for k, v in res.items()}

if __name__ == "__main__":
    t = time.time()
    with Pool(12) as p: out = p.map(run_target, TARGETS)
    pickle.dump({T: {k: (v, 0) for k, v in r.items()} for T, r in out}, open(f"{S}/expA2_{TAG}.pkl", "wb"))
    print("done", time.time() - t)
