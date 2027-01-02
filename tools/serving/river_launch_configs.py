from dataclasses import make_dataclass
import json
from pathlib import Path

_DATA = json.loads((Path(__file__).resolve().parents[2] / "config" / "river_launch_profiles.json").read_text())
RiverLaunchProfile = make_dataclass("RiverLaunchProfile", [(k, object) for k in _DATA["profiles"][0]], frozen=True)
RIVER_PROFILES = tuple(RiverLaunchProfile(**{**r, "engram_layers": tuple(r["engram_layers"])}) for r in _DATA["profiles"])
_BY_ID = {s.profile_id: s for s in RIVER_PROFILES}


def get_river_profile(pid):
    if pid not in _BY_ID:
        raise KeyError(f"unknown river profile: {pid}")
    return _BY_ID[pid]


def render_launch_env(pid):
    s = get_river_profile(pid)
    env = {k: str(getattr(s, f)) for k, f in _DATA["env_map"]}
    env["SPARKPIPE_NO_DIRECT_DOWNLOAD"] = "1"
    if s.mandatory_prefix_bos is not None:
        env["SPARKPIPE_MANDATORY_PREFIX_BOS"] = str(s.mandatory_prefix_bos)
    if s.engram_layers:
        env["SPARKPIPE_ENGRAM_LAYERS"] = ",".join(map(str, s.engram_layers))
    return env
