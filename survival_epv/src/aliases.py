"""Merge duplicate player ids (data/player_id_aliases.csv) in the season aggregates, per the data README."""
from src.data import read_csv
_AL = read_csv("player_id_aliases.csv")
ALIAS = dict(zip(_AL.player_id, _AL.canonical_player_id))
def canon(pid):
    return ALIAS.get(pid, pid)
def read_agg(name):
    """Read a season aggregate CSV, drop traded players' 'total' rows and map player ids to canonical ids."""
    A = read_csv(f"aggregates/{name}")
    A = A[A.team_name != "total"].copy(); A["player_id"] = A.player_id.map(canon)
    return A
