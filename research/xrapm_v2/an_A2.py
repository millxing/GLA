import sys, pickle, numpy as np, pandas as pd
r=pickle.load(open(f"expA2_{sys.argv[1]}.pkl","rb"))
Ts=sorted(r)
keys=sorted({k for T in Ts for k in r[T]})
def agg(k, phase):
    sel=[T for T in Ts if (T<="2014-15")==(phase=="dev") and k in r[T]]
    return np.concatenate([r[T][k][0] for T in sel]), sel
rows=[]
for k in keys:
    row=dict(model=k[0],W=k[1],d=k[2],lam=k[3])
    for ph in ["dev","test"]:
        e,sel=agg(k,ph); base,_=agg(("intercept",k[1],k[2],0),ph)
        row[ph+"_rmse"]=np.sqrt(e.mean()); row[ph+"_r2"]=100*(1-e.mean()/base.mean())
    rows.append(row)
df=pd.DataFrame(rows)
for m in ["rapm","mixed","featonly"]:
    print(m); print(df[df.model==m].sort_values("dev_r2",ascending=False).head(6).round(3).to_string(index=False))
