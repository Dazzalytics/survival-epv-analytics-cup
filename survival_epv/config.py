"""Survival EPV: configuration (single source of truth)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repository root
# Data: read straight from SkillCorner's open-data repository into memory (nothing is written to disk).
# DATA_DIR is only used if you point SC_DATA_DIR at a local clone of SkillCorner/opendata-basketball/data.
DATA_REPO = "SkillCorner/opendata-basketball"
DATA_COMMIT = os.environ.get("SC_DATA_COMMIT", "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66")   # pinned version
DATA_DIR = os.environ.get("SC_DATA_DIR")                                   # optional local copy
OUT_DIR = os.environ.get("SEPV_OUT_DIR", os.path.join(ROOT, "outputs"))
CACHE_DIR = os.path.join(OUT_DIR, "work")        # model features and intermediate tables (no raw data)
FIG_DIR = os.path.join(OUT_DIR, "figures")
ABLATIONS = os.environ.get("SEPV_ABLATIONS") == "1"    # feature ablations (adds ~40 min; not needed for the README)
GAME_IDS = [114243, 114234, 114169, 114099, 114086, 178442, 179612, 184439, 188630, 191313]

FPS = 25
SAMPLE_STEP = 5            # train at 5 fps
HAZARD_FRAMES = 25         # 1 s hazard window
SEEDS = [0, 1, 2]

# FIBA geometry (feet), offense attacks -x after orientation
HOOP = (-40.76, 0.0)       # FIBA: 1.575 m from baseline; best match to event "distance" (median |diff| 0.17 ft)
BASELINE_X = -45.93
RA_RADIUS = 4.1
PAINT_HALF_WIDTH = 8.04
PAINT_X_MAX = BASELINE_X + 19.03
THREE_RADIUS = 22.15
CORNER_THREE_Y = 21.65
RIM_ZONE_FT = 8.0
LANE_WIDTH_FT = 3.0
DEF_CLOSE_SPEED = 15.0     # ft/s, assumed defender reaction/closing speed for lane race
OPEN_LANE_FT = 6.0

ZONES = ["rim", "paint", "mid", "corner3", "above3"]
ZONE_PTS = {"rim": 2, "paint": 2, "mid": 2, "corner3": 3, "above3": 3}
END_CLASSES = ["fga", "ft_trip", "to", "other"]
HAZ_CLASSES = ["none", "shot", "to", "foul"]
OUTCOME_CLASSES = ["2pt_make", "2pt_miss", "3pt_make", "3pt_miss", "and_one", "shooting_foul",
                   "ft_trip", "turnover", "other"]

# Fields that must never appear as model inputs (leakage guard; enforced in tests)
BANNED_FEATURE_SUBSTRINGS = ["shotQuality", "sq", "outcome", "ptsScored", "endLoc", "time_left", "poss_frac",
                             "assisted", "blocked", "direct", "Outcomes", "ledToShot", "blowby", "endDistance",
                             "receiver", "made", "target"]
