"""Regression checks for the deployed three-leg controller and policy file."""

import math

import numpy as np
import pytest

from instantmimic.envs.leaper.tripod import LEGS
from instantmimic.envs.leaper.tripod_policy import RUN, SHAPE, WALK, LearnedTripod


def create(leg, kind="flat", weights=None):
    return LearnedTripod(
        f"data/leaper/terrain/live_{kind}.xml",
        leg,
        np.r_[-9.0, 0.0, 5.17, 1.0, np.zeros(15)],
        np.zeros(18),
        weights,
    )


@pytest.mark.parametrize("leg", LEGS)
def test_learned_tripod_walk_run_turn_stop(leg):
    bot = create(leg)
    assert bot.model.nu == 9
    assert bot.weights.shape == SHAPE

    def advance(speed, turn):
        rows = []
        for _ in range(90):
            pose = bot.step(speed, turn)
            assert np.isfinite(pose).all()
            assert bot.data.xmat[1, 8] > 0.85
            assert not bot.data.xfrc_applied[:, :3].any()
            assert np.abs(bot.data.xfrc_applied[1, 3:]).max() <= 3800
            rows.append(bot.data.qvel.copy())
        return np.array(rows[-45:])

    walk = advance(WALK, 0)
    run = advance(RUN, 0)
    assert 0.65 < walk[:, 0].mean() < 1.4
    assert run[:, 0].mean() > walk[:, 0].mean() + 0.45
    for turn in (0.4, -0.4):
        assert advance(WALK, turn)[:, 5].mean() * np.sign(turn) > 0.18
    assert np.linalg.norm(advance(0, 0)[:, :2], axis=1).mean() < 0.3
    bot.step(0, 0, assist=False)
    assert not bot.data.xfrc_applied.any()


@pytest.mark.parametrize("leg", LEGS)
def test_policy_is_active_on_stairs(leg):
    bot = create(leg, "stairs")
    initial = bot.data.qpos[0]
    for _ in range(150):
        bot.step(RUN, 0.0)
        assert bot.data.xmat[1, 8] > 0.65
    assert bot.data.qpos[0] > initial + 3.0
    assert np.linalg.norm(bot.residual) > 0.05
    bot.reset(np.r_[-9.0, 0.0, 5.17, 1.0, np.zeros(15)], np.zeros(18))
    assert not bot.residual.any()
    assert bot.phase == bot.speed == bot.turn == bot.integral == bot.stall == 0
    assert math.isclose(bot.ground(-9.0, 0.0), 4.0, abs_tol=1e-5)


def test_invalid_policy_rejected():
    with pytest.raises(ValueError):
        create("fl", weights=np.full(SHAPE, np.nan))


@pytest.mark.parametrize("leg", LEGS)
def test_crest_adaptation_and_recovery(leg):
    bot = create(leg, "ridges")
    max_response = 0.0
    for _ in range(120):
        pose = bot.step(RUN, 0)
        assert bot.data.xmat[1, 8] > 0.65
        max_response = max(bot.crest, max_response)
    assert max_response > 0.35
    assert pose[0] > -7.5
