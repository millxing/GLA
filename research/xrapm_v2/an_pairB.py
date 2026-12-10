import sys,pickle,numpy as np
r=pickle.load(open(f"expA2_{sys.argv[1]}.pkl","rb")); Ts=sorted(r)
def cat(k,ph):
    sel=[T for T in Ts if (T<="2014-15")==(ph=="dev") and k in r[T]]
    return np.concatenate([r[T][k][0] for T in sel])
a=eval(sys.argv[2]); b=eval(sys.argv[3])
for ph in ["dev","test"]:
    ea,eb=cat(a,ph),cat(b,ph); d=ea-eb; n=len(d); base=cat(("intercept",a[1],a[2],0),ph)
    print(f"{ph}: games={n} gain={d.mean():.3f}±{d.std()/np.sqrt(n):.3f} z={d.mean()/(d.std()/np.sqrt(n)):.1f}  R2 {100*(1-ea.mean()/base.mean()):.1f}->{100*(1-eb.mean()/base.mean()):.1f}")
