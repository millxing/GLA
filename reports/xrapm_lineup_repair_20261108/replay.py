import sys,json,time,hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'backend'))
from admin.xrapm.lineups import reconstruct_game_lineups
fingerprint={name:hashlib.sha256((Path(__file__).resolve().parents[2]/'backend/admin/xrapm'/name).read_bytes()).hexdigest() for name in ['lineups.py','possessions.py','stints.py','design_matrix.py']}
s=sys.argv[1]; limit=int(sys.argv[2]) if len(sys.argv)>2 else 0
p=Path('/tmp/gla_lineup_investigation')/s
if not (p/'events.parquet').exists():
 from admin.xrapm.canonical import build_games,build_box_player_game,build_pbp_events
 from admin.xrapm.loaders import load_team_logs,load_traditional_players,load_pbp
 root=Path('/Users/robschoen/Dropbox/CC/NBA_Data');p.mkdir(parents=True,exist_ok=True)
 games=build_games(load_team_logs(root,s),season=s)
 box=build_box_player_game(load_traditional_players(root,s))
 raw,_,_=load_pbp(root,s);events=build_pbp_events(raw,games)
 for name,frame in [('games',games),('box',box),('events',events)]:frame.to_parquet(p/(name+'.parquet'),index=False)
games=pd.read_parquet(p/'games.parquet');box=pd.read_parquet(p/'box.parquet');events=pd.read_parquet(p/'events.parquet')
if limit:games=games.head(limit)
bg=dict(tuple(box.groupby('game_id')));eg=dict(tuple(events.groupby('game_id')));frames=[];t=time.time()
for i,(_,g) in enumerate(games.iterrows()):
 r=reconstruct_game_lineups(eg[g.game_id],bg[g.game_id],game_id=g.game_id,season=s,home_team_id=int(g.home_team_id),away_team_id=int(g.away_team_id));frames.append(r)
 if (i+1)%100==0:print(s,i+1,round(time.time()-t,1),flush=True)
r=pd.concat(frames,ignore_index=True);r.to_parquet(p/f'repaired_{len(games)}.parquet',index=False)
d=r.end_elapsed-r.start_elapsed
summary=dict(code_sha256=fingerprint,games=len(games),valid_time=float(d[r.valid_lineup].sum()/d.sum()),valid_segments=float(r.loc[d.gt(0),'valid_lineup'].mean()),invalid_games=int(r.loc[~r.valid_lineup & d.gt(0),'game_id'].nunique()),errors=r.loc[~r.valid_lineup & d.gt(0),'error'].value_counts().head(15).to_dict(),seconds=round(time.time()-t,1))
print(json.dumps(summary),flush=True);(p/f'repaired_summary_{len(games)}.json').write_text(json.dumps(summary,indent=2))
