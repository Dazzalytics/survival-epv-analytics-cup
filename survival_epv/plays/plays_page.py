"""Build the eight-plays page (labelled key frames + replay with held-out EPV) into outputs/. The page embeds tracking
coordinates for these plays, so it is generated locally and never committed."""
import json, os
import numpy as np, pandas as pd
import config as C
from src.data import load_all_events, load_game_data, tracking_frames

PLAYS = [  # (id, chanceId, theme)
    ("switch-miss", "chance-184439-3-115", "finish"),
    ("hunt", "chance-114243-4-194", "hunt"),
    ("attack", "chance-179612-2-64", "attack"),
    ("late-closeout", "chance-191313-1-7", "late"),
    ("tight-closeout", "chance-184439-3-129", "tight"),
    ("under-three", "chance-179612-1-6", "under"),
    ("pair-slow", "chance-191313-3-109", "pair"),
    ("pair-hard", "chance-179612-4-199", "pair"),
]
E = load_all_events()
ch = E['chances'].set_index('id')
role = {}
FP = pd.read_csv(f'{C.OUT_DIR}/frame_predictions.csv.gz', usecols=['cid', 'frame', 'epv', 'h_to', 'v_shot_now', 'b_h_d1'])
STEP = 2
want = {}
meta = {}
for pid_, cid, theme in PLAYS:
    c = ch.loc[cid]; g = int(c.gid)
    ev = {k: E[k][E[k].chanceId == cid] for k in ['picks', 'shots', 'closeouts', 'posts', 'isolations', 'passes', 'drives', 'touches']}
    keyf = []
    for r in ev['picks'].itertuples(): keyf.append(int(r.frame))
    for r in ev['closeouts'].itertuples(): keyf.append(int(r.touchFrame))
    for r in ev['shots'].itertuples(): keyf.append(int(r.startFrame))
    f_end = int(c.endFrame) + 20
    f_start = max(int(c.startFrame), min(keyf) - 90) if keyf else int(c.startFrame)
    frames = list(range(f_start, f_end + 1, STEP))
    want.setdefault(g, set()).update(frames)
    meta[pid_] = dict(cid=cid, gid=g, theme=theme, frames=frames, chance=c, ev=ev)

trk = {}
for g, fs in want.items():
    trk[g] = tracking_frames(g, fs)
    print(g, len(trk[g]), 'frames')

def jl(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else round(float(x), 3)
    return x

result = []
for pid_, m in meta.items():
    g = m['gid']; gd = load_game_data(g); c = m['chance']
    names = {}
    for side in ['homeTeam', 'awayTeam']:
        for p in gd[side]['players']:
            names[p['playerId']] = dict(name=p['lastName'], jersey=p.get('jersey', ''), team=gd[side]['teamId'])
    teams = {gd['homeTeam']['teamId']: gd['homeTeam']['teamName'], gd['awayTeam']['teamId']: gd['awayTeam']['teamName']}
    off, de = int(c.offTeamId), int(c.defTeamId)
    # orientation: offense attacks the hoop on the side of the chance's end location
    bx = [trk[g][fi]['ball']['xyz'][0] for fi in m['frames'] if fi in trk[g] and trk[g][fi].get('ball')]
    flip = 1 if np.median(bx) < 0 else -1      # rotate so the offense attacks the hoop at x = -40.8 (events are already in this frame)
    F = []
    for fi in m['frames']:
        r = trk[g].get(fi)
        if not r: continue
        pl = []
        for p in r['homePlayers'] + r['awayPlayers']:
            x, y = p['xyz'][0] * flip, p['xyz'][1] * flip
            pl.append([int(p['playerId']), round(x, 2), round(y, 2)])
        b = r['ball']; ball = [round(b['xyz'][0] * flip, 2), round(b['xyz'][1] * flip, 2), round(b['xyz'][2], 2)] if b else None
        F.append(dict(f=fi, sc=r.get('shotClock'), gc=round(r['gameClock'], 1), p=pl, b=ball))
    fp = FP[FP.cid == m['cid']].sort_values('frame')
    epv = [[int(a), round(float(b), 3), round(float(h), 4)] for a, b, h in zip(fp.frame, fp.epv, fp.h_to)]
    players = {}
    for pidd in {p[0] for fr in F for p in fr['p']}:
        n = names.get(pidd, dict(name=str(pidd), jersey='', team=None))
        players[pidd] = dict(name=n['name'], jersey=n['jersey'], off=n['team'] == off, role=role.get(pidd))
    ev = {}
    for k, d in m['ev'].items():
        keep = [col for col in d.columns if col not in ('season', 'gameId', 'possessionId', 'gid', 'period')]
        recs = []
        for row in d[keep].to_dict(orient='records'):
            rr = {}
            for kk, vv in row.items():
                pass
                if isinstance(vv, float) and np.isnan(vv): vv = None
                rr[kk] = jl(vv) if not isinstance(vv, list) else vv
            recs.append(rr)
        ev[k] = recs
    result.append(dict(id=pid_, theme=m['theme'], cid=m['cid'], gid=g, period=int(c.period), off=teams[off], de=teams[de],
                       pts=int(c.ptsScored), outcome=c.outcome, startShotClock=jl(c.startShotClock),
                       frames=F, epv=epv, players={str(k): v for k, v in players.items()}, ev=ev))
# the opening pair's catch has a second, far closeout (Kurucs); keep the matched one only
for r in result:
    if r["id"] == "pair-slow": r["ev"]["closeouts"] = [c for c in r["ev"]["closeouts"] if c["ballhandlerDefId"] == 58771]
    for k in ["passes", "drives", "touches"]: r["ev"].pop(k, None)
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda n: open(os.path.join(HERE, n), encoding="utf-8").read()
data = json.dumps(result, separators=(",", ":"), default=jl)
page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        + rd("page_head.html") + '</head>\n<body>\n' + rd("page_body.html") + '<script type="application/json" id="play-data">' + data
        + '</script>\n<script>\n' + rd("page_script.js") + '</script>\n</body>\n</html>\n')
os.makedirs(C.OUT_DIR, exist_ok=True)
open(f"{C.OUT_DIR}/coverage_findings_in_eight_plays.html", "w", encoding="utf-8").write(page)
print("plays page:", f"{C.OUT_DIR}/coverage_findings_in_eight_plays.html")
