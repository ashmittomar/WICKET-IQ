import argparse, json
from pathlib import Path
from collections import defaultdict, deque
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / 'dataset/processed/match_metadata.jsonl'
DELIVERY_DIR = ROOT / 'dataset/processed/deliveries'
OUT = ROOT / 'dataset/processed/features'
COMPS = ('IPL', 'T20I', 'BBL', 'WPL')
SNAPSHOTS = (36, 60, 90)
CREDITED = {'bowled','caught','caught and bowled','lbw','stumped','hit wicket'}

def unwrap(v):
    while isinstance(v, list) and len(v) == 1: v = v[0]
    return v

def values(v):
    if not isinstance(v, list): return []
    return [str(x).strip() for item in v if (x := unwrap(item)) not in (None, '')]

def metadata_row(outer):
    raw = outer.get('metadata_json', {})
    if isinstance(raw, str): raw = json.loads(raw)
    if not isinstance(raw, dict): return None
    comp = str(outer.get('competition','')).upper()
    if comp == 'IPL':
        teams = values(raw.get('teams', [])); dates = raw.get('dates', [])
        date = unwrap(dates[0]) if isinstance(dates, list) and dates else unwrap(dates)
        outcome, toss = raw.get('outcome') or {}, raw.get('toss') or {}
        winner = outcome.get('winner') if isinstance(outcome, dict) else None
        tw = toss.get('winner') if isinstance(toss, dict) else None
        td = toss.get('decision') if isinstance(toss, dict) else None
        season, venue, city, mt = raw.get('season'), raw.get('venue'), raw.get('city'), raw.get('match_type')
    else:
        teams = values(raw.get('team', []))
        # Some CSV metadata has multiple nested date values; use the first.
        date_value = raw.get('date')
        while isinstance(date_value, list):
            if not date_value:
                date_value = None
                break
            date_value = date_value[0]
        date = unwrap(date_value)
        winner, tw, td = unwrap(raw.get('winner')), unwrap(raw.get('toss_winner')), unwrap(raw.get('toss_decision'))
        season, venue, city, mt = (unwrap(raw.get(k)) for k in ('season','venue','city','match_type'))
    if isinstance(date, (list, tuple, dict)):
        date = None
    dt = pd.to_datetime(date, errors='coerce')
    return {'match_id':str(outer.get('match_id','')), 'competition':comp, 'teams':teams,
            'team_1':teams[0] if len(teams)>0 else None, 'team_2':teams[1] if len(teams)>1 else None,
            'winner':str(winner).strip() if winner not in (None,'') else None,
            'toss_winner':str(tw).strip() if tw not in (None,'') else None,
            'toss_decision':str(td).strip().casefold() if td not in (None,'') else None,
            'season':str(season) if season not in (None,'') else 'Unknown',
            'venue':str(venue) if venue not in (None,'') else 'Unknown',
            'city':str(city) if city not in (None,'') else 'Unknown',
            'match_type':str(mt) if mt not in (None,'') else 'T20', 'match_date':dt}

def load_meta(comp):
    rows=[]
    with META.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            o=json.loads(line)
            if str(o.get('competition','')).upper()==comp:
                r=metadata_row(o)
                if r and r['match_id']: rows.append(r)
    m=pd.DataFrame(rows)
    if m.empty: raise ValueError(f'No metadata for {comp}')
    if m.match_id.duplicated().any(): raise ValueError(f'Duplicate metadata IDs: {comp}')
    return m

def build_winner(comp, meta):
    f=pd.read_parquet(OUT/'match_features.parquet')
    f['match_id']=f.match_id.astype(str); f['competition']=f.competition.astype(str).str.upper()
    f=f[f.competition.eq(comp)].copy()
    d=f.merge(meta.drop(columns='teams'),on='match_id',how='left',validate='one_to_one')
    valid=d.team_1.notna() & d.team_2.notna() & d.winner.notna() & (d.winner.eq(d.team_1)|d.winner.eq(d.team_2))
    d=d.loc[valid].copy()
    for c in ('match_id','competition','team_1','team_2','winner','toss_winner','toss_decision','season','venue','city','match_type'):
        if c in d: d[c]=d[c].astype('string')
    save(d,f'{comp.lower()}_training_dataset.parquet')
    print(f'{comp} winner: {d.shape}; excluded {len(f)-len(d)} unlabelled/invalid')

def load_deliveries(comp, meta):
    p=DELIVERY_DIR/f'{comp.lower()}_deliveries.parquet'
    if not p.exists(): raise FileNotFoundError(p)
    d=pd.read_parquet(p); d['match_id']=d.match_id.astype(str)
    d=d.merge(meta[['match_id','teams','match_date','season','venue','city']],on='match_id',how='inner',validate='many_to_one')
    d['innings']=pd.to_numeric(d.innings,errors='coerce')
    return d[d.innings.isin([1,2])].copy()

def save(df,name):
    OUT.mkdir(parents=True,exist_ok=True); p=OUT/name; df.to_parquet(p,index=False); print('  saved',p)

def build_innings(comp, d):
    for c in ('total_runs','batter_runs','total_extras','wides','no_balls','is_wicket'):
        d[c]=pd.to_numeric(d[c],errors='coerce').fillna(0)
    d['legal']=(d.wides.eq(0)&d.no_balls.eq(0)).astype(int); rows=[]
    for (mid,inn),g in d.groupby(['match_id','innings'],sort=False):
        g=g.reset_index(drop=True); final=int(g.total_runs.sum()); g['balls']=g.legal.cumsum()
        for threshold in SNAPSHOTS:
            ix=g.index[g.balls.ge(threshold)]
            if len(ix)==0: continue
            i=int(ix[0]); pre=g.iloc[:i+1]; s=g.iloc[i]; balls=int(s.balls); runs=int(pre.total_runs.sum()); wk=int(pre.is_wicket.sum())
            rows.append({'match_id':str(mid),'competition':comp,'innings':int(inn),'season':str(s.season),'match_date':s.match_date,'venue':str(s.venue),'city':str(s.city),'batting_team':str(s.batting_team),'snapshot_balls':threshold,'legal_balls':balls,'runs_so_far':runs,'wickets_so_far':wk,'batter_runs_so_far':int(pre.batter_runs.sum()),'extras_so_far':int(pre.total_extras.sum()),'fours_so_far':int(pre.batter_runs.eq(4).sum()),'sixes_so_far':int(pre.batter_runs.eq(6).sum()),'wides_so_far':int(pre.wides.sum()),'no_balls_so_far':int(pre.no_balls.sum()),'current_run_rate':runs/(balls/6),'balls_remaining':max(0,120-balls),'wickets_remaining':max(0,10-wk),'final_score':final})
    r=pd.DataFrame(rows)
    if r.empty or r.duplicated(['match_id','innings','snapshot_balls']).any() or (r.final_score<r.runs_so_far).any() or (r.wickets_so_far>10).any(): raise ValueError(f'Innings validation failed: {comp}')
    save(r,f'{comp.lower()}_innings_prediction.parquet'); print(f'{comp} innings: {r.shape}')

def opponent(team, teams):
    return next((str(t) for t in teams if str(t)!=str(team)), 'Unknown')

def historical_player_dataset(comp,d,role):
    player='batter' if role=='batter' else 'bowler'
    d=d.dropna(subset=[player,'batting_team']).copy()
    cols=['batter_runs','wides','no_balls']
    for c in cols: d[c]=pd.to_numeric(d[c],errors='coerce').fillna(0)
    d['opponent']=d.apply(lambda x:opponent(x.batting_team,x.teams),axis=1)
    if role=='batter':
        d['balls_faced']=d.wides.eq(0).astype(int); d['fours']=d.batter_runs.eq(4).astype(int); d['sixes']=d.batter_runs.eq(6).astype(int)
        keys=['match_id','match_date','season','venue','city','innings','batting_team','opponent','batter']
        a=d.groupby(keys,as_index=False,dropna=False).agg(runs_scored=('batter_runs','sum'),balls_faced=('balls_faced','sum'),fours=('fours','sum'),sixes=('sixes','sum'))
    else:
        d['legal_balls']=(d.wides.eq(0)&d.no_balls.eq(0)).astype(int); d['runs_conceded']=d.batter_runs+d.wides+d.no_balls
        d['wickets_taken']=d.dismissal_method.fillna('').apply(lambda v:sum(x.strip().casefold() in CREDITED for x in str(v).split(',') if x.strip()))
        keys=['match_id','match_date','season','venue','city','innings','batting_team','opponent','bowler']
        a=d.groupby(keys,as_index=False,dropna=False).agg(runs_conceded=('runs_conceded','sum'),legal_balls=('legal_balls','sum'),wickets_taken=('wickets_taken','sum'))
    a=a.sort_values(['match_date','match_id','innings',player]).reset_index(drop=True)
    hist=defaultdict(list); recent=defaultdict(lambda:deque(maxlen=5)); rows=[]
    for date,g in a.groupby('match_date',sort=True):
        updates=[]
        for _,x in g.iterrows():
            h=hist[x[player]]; q=recent[x[player]]; prev_runs=sum(z['runs'] for z in h); prev_balls=sum(z['balls'] for z in h); prev_wk=sum(z.get('wk',0) for z in h)
            recent_runs=sum(z['runs'] for z in q); recent_balls=sum(z['balls'] for z in q); recent_wk=sum(z.get('wk',0) for z in q)
            row={'match_id':x.match_id,'competition':comp,'match_date':x.match_date,'season':str(x.season),'venue':str(x.venue),'city':str(x.city),'batting_team':str(x.batting_team),'opponent':str(x.opponent),player:str(x[player]),'innings':int(x.innings),'previous_innings':len(h),'previous_matches':len({z['match_id'] for z in h})}
            if role=='batter':
                row.update(historical_runs=prev_runs,historical_balls=prev_balls,historical_average=prev_runs/len(h) if h else 0,historical_strike_rate=prev_runs/prev_balls*100 if prev_balls else 0,recent5_average=recent_runs/len(q) if q else 0,recent5_strike_rate=recent_runs/recent_balls*100 if recent_balls else 0,recent5_innings=len(q),runs_scored=int(x.runs_scored),balls_faced=int(x.balls_faced),fours=int(x.fours),sixes=int(x.sixes))
                item={'match_id':x.match_id,'runs':int(x.runs_scored),'balls':int(x.balls_faced)}
            else:
                row.update(historical_wickets=prev_wk,historical_runs_conceded=prev_runs,historical_balls=prev_balls,historical_economy=prev_runs*6/prev_balls if prev_balls else 0,historical_average=prev_runs/prev_wk if prev_wk else 0,historical_strike_rate=prev_balls/prev_wk if prev_wk else 0,recent5_wickets=recent_wk,recent5_economy=recent_runs*6/recent_balls if recent_balls else 0,wickets_taken=int(x.wickets_taken),runs_conceded=int(x.runs_conceded),legal_balls=int(x.legal_balls))
                item={'match_id':x.match_id,'runs':int(x.runs_conceded),'balls':int(x.legal_balls),'wk':int(x.wickets_taken)}
            rows.append(row); updates.append((x[player],item))
        for name,item in updates: hist[name].append(item); recent[name].append(item)
    result=pd.DataFrame(rows)
    if result.empty or result.isna().any().any(): raise ValueError(f'{comp} {role} dataset empty/has missing values')
    if result.duplicated(['match_id','innings','batting_team',player]).any(): raise ValueError(f'{comp} {role} duplicates found')
    save(result,f'{comp.lower()}_{role}_prediction.parquet'); print(f'{comp} {role}: {result.shape}')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--competition',default='ALL'); args=p.parse_args()
    comps=COMPS if args.competition.upper()=='ALL' else (args.competition.upper(),)
    if any(c not in COMPS for c in comps): raise ValueError(f'Choose ALL or {COMPS}')
    for comp in comps:
        meta=load_meta(comp); print(f'\n===== {comp}: metadata {len(meta)} =====')
        build_winner(comp,meta)
        deliveries=load_deliveries(comp,meta); print('deliveries:',len(deliveries))
        build_innings(comp,deliveries.copy())
        historical_player_dataset(comp,deliveries.copy(),'batter')
        historical_player_dataset(comp,deliveries.copy(),'bowler')

if __name__=='__main__': main()
