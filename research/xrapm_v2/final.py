import sys, os
sys.path.insert(0, "/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad")
os.environ["NL"]="0"
from xr_lib import *
YEARS=list(range(2000,2026)); SEAS=[season_str(y) for y in YEARS]
data=Data(SEAS,v2=True,wmode="time")
bf={s:box_features(data.box[s]) for s in SEAS}
def blend3(i,tabs):
    f=tabs.get(SEAS[i]); f1=tabs.get(SEAS[i-1]) if i>=1 else None; f2=tabs.get(SEAS[i-2]) if i>=2 else None
    return blend_box_feats(blend_box_feats(f,f1,0.6),f2,0.36)
Zown={s:feature_matrix(data,s,blend3(i,bf)) for i,s in enumerate(SEAS)}
grams={s:SeasonGram(data,s,Zown[s]) for s in SEAS}
LAM_X, LAM_R, W, D = 8000.0, 4000.0, 8, 0.6
rows=[]
names={}
for s in SEAS:
    b=data.box[s]; 
    for p,n in zip(b.player_id.astype(int),b.player_name): names[p]=n
for i,s in enumerate(SEAS):
    wins=[SEAS[i-j] for j in range(1,W) if i-j>=0]
    G,b=combine([grams[s]]+[grams[x] for x in wins],[1.0]+[D**j for j in range(1,len(wins)+1)])
    thx=solve(G,b,data.P,LAM_X,use_feats=True,feat_ridge=1e5)
    thr=solve(G,b,data.P,LAM_R,use_feats=False)
    X,y,w=data.stint_arrays(s)
    on=np.asarray(abs(X).T@w).ravel()           # team possessions on court
    mins=data.box[s].groupby(data.box[s].player_id.astype(int)).minutes.sum()
    Zs=Zown[s]; prior=Zs@thx[:K]
    # approximate standard error from the ridge posterior
    pl=np.arange(K+1,K+1+data.P); act=pl[G.diagonal()[pl]>0]; I=np.concatenate([np.arange(K+1),act])
    M=G[I][:,I].toarray(); M[np.arange(K+1),np.arange(K+1)]+=1e5; M[np.arange(K+1,len(I)),np.arange(K+1,len(I))]+=LAM_X
    pred=(X@Zs)@thx[:K]+thx[K]+X@thx[K+1:]; sigma2=float((w*(y-pred)**2).sum()/w.sum())*float(w.sum())/float(w.sum())  # per-unit-weight variance
    Minv=np.linalg.inv(M); se_all=np.sqrt(np.diag(Minv)*sigma2)
    se=np.full(data.P,np.nan); se[act-(K+1)]=se_all[K+1:]
    for j in np.where(on>0)[0]:
        pid=int(data.pids[j])
        rows.append(dict(season=s,player_id=pid,player_name=names.get(pid,""),minutes=float(mins.get(pid,0)),team_poss=float(on[j]),
            xRAPM=float(prior[j]+thx[K+1+j]),RAPM=float(thr[K+1+j]),box_prior=float(prior[j]),xRAPM_resid=float(thx[K+1+j]),se=float(se[j])))
df=pd.DataFrame(rows); df.to_csv(f"{S}/xrapm_v2_player_seasons.csv",index=False)
print(len(df))
