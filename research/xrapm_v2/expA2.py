"""Protocol A v2: game-level scoring + paired per-game errors, wider grid."""
import sys, os, itertools, time, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad")
from xr_lib import *
from multiprocessing import Pool

YEARS = list(range(2000, 2026)); SEAS = [season_str(y) for y in YEARS]
V2 = os.environ.get('V2','1')=='1'; WM = os.environ.get('WM','poss'); TAG = os.environ.get('TAG','v2')
data = Data(SEAS, v2=V2, wmode=WM)
bf = {s: box_features(data.box[s]) for s in SEAS}
Zlag, grams = {}, {}
for i, s in enumerate(SEAS):
    prev = SEAS[i - 1] if i > 0 else None
    prev2 = SEAS[i - 2] if i > 1 else None
    fb = blend_box_feats(bf[prev] if prev else None, bf[prev2] if (prev2 and os.environ.get('LAGS','1')=='2') else None)
    Zlag[s] = feature_matrix(data, s, fb)
    if prev: grams[s] = SeasonGram(data, s, Zlag[s], gt_weight=float(os.environ.get('GT','1.0')))
tests = {s: data.stint_arrays(s) for s in SEAS[1:]}
gcode = {}
for s in SEAS[1:]:
    _, inv = np.unique(data.stints[s].game_id.values, return_inverse=True); gcode[s] = inv

TARGETS = [season_str(y) for y in range(2004, 2026)]
WINDOWS = [2, 3, 5, 8]
DECAYS = [1.0, 0.8, 0.6]
LAMS = [4000, 8000, 16000, 32000, 64000]

def run_target(T):
    yT = YEARS[SEAS.index(T)]
    X, y, w = tests[T]; XZ = X @ Zlag[T]; gc = gcode[T]; ng = gc.max() + 1
    actual = np.bincount(gc, weights=y * w / 100.0, minlength=ng)
    def score(th):
        pred = XZ @ th[:K] + th[K] + X @ th[K + 1:]
        gm = np.bincount(gc, weights=pred * w / 100.0, minlength=ng)
        return (actual - gm) ** 2, float((w * (y - pred) ** 2).sum() / w.sum())
    res = {}
    for W, d in itertools.product(WINDOWS, DECAYS):
        wins = [season_str(yT - k) for k in range(1, W + 1) if yT - k >= 2001]
        if len(wins) < min(W, yT - 2001): continue
        wts = [d ** (k - 1) for k in range(len(wins))]
        G, b = combine([grams[s] for s in wins], wts)
        res[("intercept", W, d, 0)] = score(solve(G, b, data.P, 1e12, use_feats=False))
        for lam in LAMS:
            res[("rapm", W, d, lam)] = score(solve(G, b, data.P, lam, use_feats=False))
            res[("mixed", W, d, lam)] = score(solve(G, b, data.P, lam, use_feats=True, feat_ridge=float(os.environ.get('FR','300'))))
        res[("featonly", W, d, 0)] = score(solve(G, b, data.P, 1e12, use_feats=True, feat_ridge=float(os.environ.get('FR','300'))))
    return T, res

if __name__ == "__main__":
    t = time.time()
    with Pool(12) as p: out = p.map(run_target, TARGETS)
    pickle.dump(dict(out), open(f"{S}/expA2_{TAG}.pkl", "wb"))
    print("done", time.time() - t)
