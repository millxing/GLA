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
    out = {"rapm": [], "mixed": [], "int": []}
    for k in range(NF):
        tr_df = st[folds != k].reset_index(drop=True); te_df = st[folds == k].reset_index(drop=True)
        tabs = dict(bf); tabs[T] = box_features(box[bfold != k])
        ZT = feature_matrix(data, T, blend3(i, tabs)); gT = SeasonGram(data, T, ZT, stint_df=tr_df)
        X, y, w = data.stint_arrays(T, te_df); XZ = X @ ZT
        _, inv = np.unique(te_df.game_id.values, return_inverse=True); ng = inv.max() + 1
        actual = np.bincount(inv, weights=y * w / 100.0, minlength=ng)
        wins = [season_str(yT - j) for j in range(1, 8) if yT - j >= 2000]
        G, b = combine([gT] + [grams[s] for s in wins], [1.0] + [0.6 ** j for j in range(1, len(wins) + 1)])
        for name, th in (("rapm", solve(G, b, data.P, 4000, use_feats=False)), ("mixed", solve(G, b, data.P, 8000, use_feats=True, feat_ridge=1e5)), ("int", solve(G, b, data.P, 1e12, use_feats=False))):
            pred = XZ @ th[:K] + th[K] + X @ th[K + 1:]
            out[name].append((actual, np.bincount(inv, weights=pred * w / 100.0, minlength=ng)))
    return T, {n: (np.concatenate([a for a, _ in v]), np.concatenate([p for _, p in v])) for n, v in out.items()}
if __name__ == "__main__":
    with Pool(12) as p: res = dict(p.map(run_target, TARGETS))
    def parts(ph, n):
        sel = [T for T in TARGETS if (T <= "2014-15") == (ph == "dev")]
        a = np.concatenate([res[T][n][0] for T in sel]); p_ = np.concatenate([res[T][n][1] for T in sel]); i_ = np.concatenate([res[T]["int"][1] for T in sel])
        return a, i_, p_ - i_
    for n in ["rapm", "mixed"]:
        a, i_, pe = parts("dev", n); c = float((( a - i_) * pe).sum() / (pe * pe).sum())
        out = []
        for ph in ["dev", "test"]:
            a, i_, pe = parts(ph, n)
            base = ((a - i_) ** 2).sum()
            out.append((100 * (1 - ((a - i_ - pe) ** 2).sum() / base), 100 * (1 - ((a - i_ - c * pe) ** 2).sum() / base)))
        print(n, "c(dev-fit)=%.3f" % c, " R2 uncal/cal dev: %.2f/%.2f  test: %.2f/%.2f" % (out[0] + out[1]))
    # paired test after calibration
    for ph in ["dev", "test"]:
        ar, ir, pr = parts(ph, "rapm"); am, im, pm = parts(ph, "mixed")
        cr = float(((parts("dev", "rapm")[0] - parts("dev", "rapm")[1]) * parts("dev", "rapm")[2]).sum() / (parts("dev", "rapm")[2] ** 2).sum())
        cm = float(((parts("dev", "mixed")[0] - parts("dev", "mixed")[1]) * parts("dev", "mixed")[2]).sum() / (parts("dev", "mixed")[2] ** 2).sum())
        d = (ar - ir - cr * pr) ** 2 - (am - im - cm * pm) ** 2
        print(ph, "calibrated RAPM vs calibrated xRAPM: gain=%.3f +/- %.3f (z=%.1f)" % (d.mean(), d.std() / np.sqrt(len(d)), d.mean() / (d.std() / np.sqrt(len(d)))))
