"""Loading SkillCorner open data straight from GitHub into memory.

The tracking files are stored with Git LFS, so they are read from GitHub's LFS media host; the event, game and
season files from raw.githubusercontent.com. Everything is read at a pinned commit (config.DATA_COMMIT) and held in
memory for the run; no raw data is written to disk. Set SC_DATA_DIR to read a local clone instead.
"""
import gzip, io, json, os, time, urllib.request
import numpy as np, pandas as pd
import config as C

EVENT_KEYS = ["possessions", "chances", "chance_players", "matchups", "shots", "free_throws", "rebounds",
              "turnovers", "fouls", "timeouts", "passes", "touches", "dribbles", "picks", "handoffs",
              "off_ball_screens", "drives", "isolations", "posts", "closeouts"]
_RAW = "https://raw.githubusercontent.com/{repo}/{sha}/data/{path}"
_LFS = "https://media.githubusercontent.com/media/{repo}/{sha}/data/{path}"
_BYTES, _EVENTS, _TRACK = {}, {}, {}


def read_bytes(path, lfs=False):
    """Bytes of a file in the data folder (e.g. 'matches/114243/114243_game_data.json'), kept in memory."""
    if path in _BYTES: return _BYTES[path]
    if C.DATA_DIR:
        with open(os.path.join(C.DATA_DIR, path), "rb") as f: b = f.read()
    else:
        url = (_LFS if lfs else _RAW).format(repo=C.DATA_REPO, sha=C.DATA_COMMIT, path=path)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r: b = r.read(); break
            except Exception:
                if attempt == 3: raise
                time.sleep(3 * (attempt + 1))
        if lfs and b[:40].startswith(b"version https://git-lfs"): raise RuntimeError(f"got an LFS pointer for {url}")
    _BYTES[path] = b
    return b


def read_json(path): return json.loads(read_bytes(path))
def read_csv(path): return pd.read_csv(io.BytesIO(read_bytes(path)))


def load_events(gid):
    if gid not in _EVENTS:
        d = read_json(f"matches/{gid}/{gid}_dynamic_events.json")
        _EVENTS[gid] = {k: pd.DataFrame(d.get(k, [])) for k in EVENT_KEYS}
    return {k: v.copy() for k, v in _EVENTS[gid].items()}

def load_game_data(gid): return read_json(f"matches/{gid}/{gid}_game_data.json")

def load_all_events():
    out = {}
    for gid in C.GAME_IDS:
        ev = load_events(gid)
        for k, df in ev.items():
            df = df.copy(); df["gid"] = gid
            out.setdefault(k, []).append(df)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}

def load_matches():
    return {m["id"]: m for m in read_json("matches.json")}

def tracking_lines(gid):
    """The tracking file of one game as decoded text lines (read from GitHub into memory)."""
    b = read_bytes(f"matches/{gid}/{gid}_tracking_data.jsonl.gz", lfs=True)
    with gzip.open(io.BytesIO(b), "rt") as f:
        for line in f: yield line

def build_tracking_cache(gid):
    """Dense arrays indexed by frameIdx: P[f, 10, 6] = (x, y, speed, isDetected, predError, valid);
    PID[f,10] player ids (home slots 0-4, away 5-9); B[f, 4] = ball (x, y, z, speed); clocks. Held in memory."""
    if gid in _TRACK: return _TRACK[gid]
    rows = [json.loads(l) for l in tracking_lines(gid)]
    F = max(r["frameIdx"] for r in rows) + 1
    P = np.full((F, 10, 6), np.nan, np.float32); PID = np.zeros((F, 10), np.int64)
    B = np.full((F, 4), np.nan, np.float32); GC = np.full(F, np.nan, np.float32); SC = np.full(F, np.nan, np.float32)
    PER = np.zeros(F, np.int8)
    for r in rows:
        fi = r["frameIdx"]; GC[fi] = r["gameClock"]; PER[fi] = r["period"]
        SC[fi] = r["shotClock"] if r["shotClock"] is not None else np.nan
        hp, ap = r["homePlayers"], r["awayPlayers"]
        if len(hp) == 5 and len(ap) == 5:
            for j, p in enumerate(hp + ap):
                P[fi, j] = (p["xyz"][0], p["xyz"][1], p["speed"], p["isDetected"], p["predError"], 1)
                PID[fi, j] = p["playerId"]
        b = r["ball"]
        if b:
            B[fi] = (b["xyz"][0], b["xyz"][1], b["xyz"][2], b["speed"])
    _TRACK[gid] = dict(P=P, PID=PID, B=B, GC=GC, SC=SC, PER=PER)
    return _TRACK[gid]

def tracking_frames(gid, frames):
    """{frameIdx: parsed record} for the requested frames only (used by the closeout and play-page steps)."""
    fs = set(frames); out = {}
    for line in tracking_lines(gid):
        i = line.find('"frameIdx":'); fi = int(line[i + 11:line.find(",", i)])
        if fi in fs: out[fi] = json.loads(line)
    return out
