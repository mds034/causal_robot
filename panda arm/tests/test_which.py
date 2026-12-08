"""The which-feature task: the hidden variable is which of the three features the human cares about."""
import numpy as np

from armgrid import ArmAction, ArmOracle
from bajcsy import BajcsyAgent
from whichgrid import PREFS, WhichGrid


def test_expected_return_route_is_straight_and_each_preference_detours():
    env = WhichGrid()
    straight = env.plan(env.start, env.expected_cost)
    assert all(a[1] == b[1] for a, b in zip(straight, straight[1:]))  # no sideways moves
    for pref in PREFS:
        env.reset(pref)
        own = env.plan(env.start, env.step_cost)
        assert sum(env.feature(s) for s in own[1:]) < sum(env.feature(s) for s in straight[1:]) - 1
        # the human's correction is still useful one step after it first sees the feature
        oracle = ArmOracle(env)
        hot = [(s, n) for s, n in zip(straight, straight[1:]) if env.feature(s) > 0][:2]
        assert hot and all(n not in [env.move(s, a) for a in oracle.optimal_actions(s)] for s, n in hot)


def test_reset_draws_every_preference_and_the_human_always_cares():
    env = WhichGrid()
    seen = set()
    for _ in range(60):
        env.reset()
        assert env.care
        seen.add(env.pref)
    assert seen == set(PREFS)


def test_bajcsy_one_feature_at_a_time_changes_a_single_weight():
    env = WhichGrid()
    env.reset('laptop')
    s = (9, 3, 1, 0)
    every = BajcsyAgent(env, alpha=0.3, mode='all')
    one = BajcsyAgent(env, alpha=0.3, mode='one')
    every.update(s, ArmAction.LEFT)
    one.update(s, ArmAction.LEFT)
    assert len(one.theta) == 4 and one.theta[0] == 1.0
    assert np.count_nonzero(one.theta[1:]) == 1
    assert one.theta[1 + PREFS.index('laptop')] > 0  # a push away from the laptop raises the laptop weight
    assert np.count_nonzero(every.theta[1:]) >= 1
