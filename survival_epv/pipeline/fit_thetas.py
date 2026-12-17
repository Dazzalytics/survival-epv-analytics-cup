import json, pandas as pd, config as C
from src.passmodel import fit_catch
df = pd.read_pickle(f"{C.CACHE_DIR}/pass_table.pkl")
th = {str(g): fit_catch(df[df.gid != g]).tolist() for g in C.GAME_IDS}
th["all"] = fit_catch(df).tolist()
json.dump(th, open(f"{C.CACHE_DIR}/catch_thetas_logo.json", "w"), indent=1); print("ok")
