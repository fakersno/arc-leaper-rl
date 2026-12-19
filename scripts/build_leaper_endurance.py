"""Separate training seed from both live courses and the previous curriculum."""
from instantmimic.envs.leaper.extreme_terrain import emit, make_atlas

if __name__ == "__main__":
    emit(make_atlas(91857, (0.60, 0.90, 1.05)), "data/leaper/terrain/endurance_atlas.xml")
