import json
from pathlib import Path
from types import SimpleNamespace

_C = Path(__file__).resolve().parents[2] / "config" / "river_launch_profiles.json"
RIVER_PROFILES = tuple(SimpleNamespace(**r) for r in json.loads(_C.read_text()))


def get_river_profile(pid):
    return next(s for s in RIVER_PROFILES if s.profile_id == pid)


def render_launch_env(pid):
    return dict(get_river_profile(pid).launch_env)
