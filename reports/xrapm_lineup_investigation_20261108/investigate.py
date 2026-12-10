import sys,json,time
from pathlib import Path
from collections import Counter
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'backend'))
from admin.xrapm import lineups as L
from admin.xrapm.canonical import build_games,build_box_player_game,build_pbp_events
from admin.xrapm.loaders import load_team_logs,load_traditional_players,load_pbp
ROOT=Path('/Users/robschoen/Dropbox/CC/NBA_Data'); OUT=Path('/tmp/gla_lineup_investigation')
original=L._name_aliases

def aliases(value):
    # Experimental rules only: preserve old aliases; strip suffixes; use all
    # surname tails and arbitrary first-name prefixes. All still team-unique.
    result=original(value)
    parts=L._clean_name(value).split()
    if parts and parts[-1] in {'jr','sr','ii','iii','iv','v'}: parts=parts[:-1]
    if len(parts)>1:
        result.update(original(' '.join(parts)))
        for start in range(1,len(parts)):
            family=' '.join(parts[start:]); result.add(family)
            for n in range(1,len(parts[0])+1): result.add(parts[0][:n]+' '+family)
    if L._clean_name(value)=='nene hilario': result.add('nene')
    if L._clean_name(value)=='enes freedom': result.update(original('Enes Kanter'))
    return result

def run(season,limit=0):
    t=time.time(); cache=OUT/season; cache.mkdir(exist_ok=True)
    if (cache/'events.parquet').exists():
        games=pd.read_parquet(cache/'games.parquet'); box=pd.read_parquet(cache/'box.parquet'); events=pd.read_parquet(cache/'events.parquet')
    else:
        games=build_games(load_team_logs(ROOT,season),season=season)
        box=build_box_player_game(load_traditional_players(ROOT,season))
        raw,source,path=load_pbp(ROOT,season)
        print('SOURCE',season,source,path,flush=True)
        events=build_pbp_events(raw,games)
        for name,df in [('games',games),('box',box),('events',events)]: df.to_parquet(cache/(name+'.parquet'),index=False)
    if limit: games=games.head(limit)
    eg=dict(tuple(events.groupby('game_id'))); bg=dict(tuple(box.groupby('game_id')))
    summaries={}
    for mode,fn in [('baseline',original),('candidate',aliases)]:
        L._name_aliases=fn
        frames=[]; unresolved=Counter(); missing=[]
        for i,(_,g) in enumerate(games.iterrows()):
            e=eg[g.game_id]; b=bg[g.game_id]; names=L._name_index(b)
            for _,s in e[e.event_type.eq('substitution')].iterrows():
                if not L._is_sub_out_only(s.description) and L._resolve_sub_in(s.team_id,s.description,names) is None:
                    unresolved[s.description]+=1
                    missing.append(dict(game_id=g.game_id,team_id=int(s.team_id),description=s.description,player_id=int(s.player_id),roster=b[b.team_id.eq(s.team_id)][['player_id','player_name']].to_dict('records')))
            r=L.reconstruct_game_lineups(e,b,game_id=g.game_id,season=season,home_team_id=int(g.home_team_id),away_team_id=int(g.away_team_id));frames.append(r)
            if (i+1)%100==0: print(season,mode,i+1,round(time.time()-t,1),flush=True)
        r=pd.concat(frames,ignore_index=True); r.to_parquet(cache/f'{mode}_{len(games)}.parquet',index=False)
        duration=r.end_elapsed-r.start_elapsed
        summaries[mode]=dict(games=len(games),segments=len(r),valid_segments=float(r.valid_lineup.mean()),valid_time=float(duration[r.valid_lineup].sum()/duration.sum()),invalid_games=r.loc[~r.valid_lineup,'game_id'].nunique(),unresolved_events=sum(unresolved.values()),unresolved=unresolved.most_common(30))
        (cache/f'{mode}_missing_{len(games)}.json').write_text(json.dumps(missing,indent=2))
        print('RESULT',season,mode,json.dumps(summaries[mode]),flush=True)
    L._name_aliases=original
    (cache/f'summary_{len(games)}.json').write_text(json.dumps(summaries,indent=2))
    print('DONE',season,round(time.time()-t,1),flush=True)
if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
