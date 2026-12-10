import sys, os, re
import numpy as np, pandas as pd
from multiprocessing import Pool
S="/private/tmp/claude-501/-Users-robschoen-Dropbox-CC-GLA/0ed4a115-e329-4a5f-aa4b-0642ab3039b9/scratchpad"
R=f"{S}/xr/intermediate"
CL=re.compile(r"PT(\d+)M([\d.]+)S")
def elapsed(period, clock):
    m=clock.str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    rem=(m[0]*60+m[1]).values
    p=period.values.astype(int)
    el=np.where(p<=4,(p-1)*720.0+(720.0-rem),4*720.0+(p-5)*300.0+(300.0-rem))
    return np.where(p<=0,0.0,el)
def do(s):
    ev=pd.read_parquet(f"{R}/pbp_events/regular/{s}.parquet",columns=["game_id","event_number","period","clock","score_home","score_away"])
    st=pd.read_parquet(f"{R}/stints/regular/{s}.parquet")
    bt=pd.read_parquet(f"{R}/box_team_game/regular/{s}.parquet")
    gm=pd.read_parquet(f"{R}/games/regular/{s}.parquet").set_index("game_id")
    ev["el"]=elapsed(ev.period,ev.clock.astype(str))
    ev["en"]=pd.to_numeric(ev.event_number,errors="coerce").fillna(0)
    ev=ev.sort_values(["game_id","el","en"],kind="stable")
    ev["sh"]=pd.to_numeric(ev.score_home,errors="coerce"); ev["sa"]=pd.to_numeric(ev.score_away,errors="coerce")
    ev[["sh","sa"]]=ev.groupby("game_id")[["sh","sa"]].ffill().fillna(0)
    ev["sh"]=ev.groupby("game_id").sh.cummax(); ev["sa"]=ev.groupby("game_id").sa.cummax()
    evg={g:(d.el.values,d.sh.values,d.sa.values) for g,d in ev.groupby("game_id")}
    ph2=np.zeros(len(st)); pa2=np.zeros(len(st))
    for g,idx in st.groupby("game_id").indices.items():
        if g not in evg: ph2[idx]=np.nan; pa2[idx]=np.nan; continue
        E,SH,SA=evg[g]
        def S_at(t):
            i=np.searchsorted(E,t,side="left")-1
            h=np.where(i>=0,SH[np.clip(i,0,None)],0); a=np.where(i>=0,SA[np.clip(i,0,None)],0)
            return h,a
        d=st.iloc[idx]
        sh0,sa0=S_at(d.start_elapsed.values); sh1,sa1=S_at(d.end_elapsed.values)
        last=d.end_elapsed.values>=E.max()
        sh1=np.where(last,SH[-1],sh1); sa1=np.where(last,SA[-1],sa1)
        ph2[idx]=sh1-sh0; pa2[idx]=sa1-sa0
    st["ph2"]=ph2; st["pa2"]=pa2
    # possession scaling to official team possessions
    poss=bt.set_index(["game_id","team_id"]).possessions
    tot=st.groupby("game_id")[["home_possessions","away_possessions"]].sum()
    hid=gm.home_team_id; aid=gm.away_team_id
    bh=pd.Series([poss.get((g,hid[g]),np.nan) for g in tot.index],index=tot.index)
    ba=pd.Series([poss.get((g,aid[g]),np.nan) for g in tot.index],index=tot.index)
    rh=(bh/tot.home_possessions.replace(0,np.nan)).rename("rh"); ra=(ba/tot.away_possessions.replace(0,np.nan)).rename("ra")
    st=st.join(rh,on="game_id").join(ra,on="game_id")
    st["tp_poss"]=(st.home_possessions*st.rh.fillna(1)+st.away_possessions*st.ra.fillna(1))/2.0
    gpos=((bh+ba)/2).rename("gp"); gsec=st.groupby("game_id").duration_seconds.sum().rename("gs")
    st=st.join(gpos,on="game_id").join(gsec,on="game_id")
    st["tp_time"]=st.duration_seconds*st.gp/st.gs
    os.makedirs(f"{R}/stints_v2/regular",exist_ok=True)
    st.to_parquet(f"{R}/stints_v2/regular/{s}.parquet")
    # fidelity: game totals vs box
    pts=bt.set_index(["game_id","team_id"]).points
    g=st.groupby("game_id").agg(a=("ph2","sum"),b=("pa2","sum"),oh=("points_home","sum"),oa=("points_away","sum"))
    bhp=pd.Series([pts.get((x,hid[x]),np.nan) for x in g.index],index=g.index); bap=pd.Series([pts.get((x,aid[x]),np.nan) for x in g.index],index=g.index)
    return s,dict(exact_new=float(((g.a==bhp)&(g.b==bap)).mean()),margin_corr_new=float(np.corrcoef(g.a-g.b,bhp-bap)[0,1]),margin_corr_old=float(np.corrcoef(g.oh-g.oa,bhp-bap)[0,1]),pts_new=float(g.a.mean()),pts_box=float(bhp.mean()),pts_old=float(g.oh.mean()),poss_scale=float(rh.mean()))
if __name__=="__main__":
    seas=[f"{y}-{(y+1)%100:02d}" for y in range(2000,2026)]
    with Pool(12) as p: out=p.map(do,seas)
    df=pd.DataFrame({s:r for s,r in out}).T.round(3); print(df.to_string())
