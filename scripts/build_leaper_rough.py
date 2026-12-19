"""Build high-difficulty training terrain."""
from instantmimic.envs.leaper.extreme_terrain import emit, make_atlas

if __name__ == "__main__":
    emit(make_atlas(7183, (0.7, 0.9, 1.0)), "data/leaper/terrain/rough_atlas.xml")
