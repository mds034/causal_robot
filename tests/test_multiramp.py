import numpy as np
import pytest

pytest.importorskip("highway_env")

from highway.multiramp import MultiRampEnv, reward_from_features  # noqa: E402
from highway.probe import LR, hold  # noqa: E402


def drive(env, policy, steps=None):
    """Drive a scripted policy to the end of the episode (or for `steps`); returns (observations, infos, rewards)."""
    u, obs_list, infos, rewards, done, t = env.unwrapped, [], [], [], False, 0
    while not done and (steps is None or t < steps):
        obs, reward, term, trunc, info = env.step(policy(u))
        obs_list.append(obs)
        infos.append(info)
        rewards.append(reward)
        done, t = term or trunc, t + 1
    return obs_list, infos, rewards


def test_courtesy_changes_only_the_reward():
    runs = {}
    for courteous in (False, True):
        env = MultiRampEnv(config={"courteous": courteous})
        env.reset(seed=3)
        runs[courteous] = drive(env, hold)
    (obs_n, info_n, r_n), (obs_c, info_c, r_c) = runs[False], runs[True]
    assert len(obs_n) == len(obs_c)
    assert all(np.array_equal(a, b) for a, b in zip(obs_n, obs_c))  # same traffic, same observations
    assert [i["features"] for i in info_n] == [i["features"] for i in info_c]
    weights = env.unwrapped.config["reward_weights"]
    for info, rn, rc in zip(info_n, r_n, r_c):
        assert rn == pytest.approx(reward_from_features(info["features"], weights["neutral"]))
        assert rc - rn == pytest.approx(weights["courteous"]["blocking"] * info["features"]["blocking"])
    assert sum(i["features"]["blocking"] for i in info_n) > 0  # holding the right lane does block ramp cars


def test_courtesy_is_sampled_with_the_prior():
    env = MultiRampEnv()
    draws = []
    for seed in range(300):
        env.reset(seed=seed)
        draws.append(env.unwrapped.courteous)
    assert 0.12 < np.mean(draws) < 0.28  # prior 0.2


def test_every_ramp_gets_a_car_and_the_ego_finishes():
    env = MultiRampEnv()
    env.reset(seed=0)
    drive(env, hold)
    u = env.unwrapped
    assert all(log["spawned"] for log in u.ramp_log)
    assert not u.vehicle.crashed and u.vehicle.position[0] > u.end_x - 30


def test_a_stopped_ramp_car_still_merges():
    env, stopped_then_merged = MultiRampEnv(), 0
    for seed in range(8):
        env.reset(seed=seed)
        drive(env, hold)
        stopped_then_merged += sum(log["min_speed"] < 5 and log["merged"] for log in env.unwrapped.ramp_log)
    assert stopped_then_merged > 0


def test_ego_cannot_enter_a_merge_lane():
    env = MultiRampEnv()
    env.reset(seed=0)
    u, lanes = env.unwrapped, env.unwrapped.config["lanes_count"]
    z0, z1 = u.merge_zones()[0]
    while u.vehicle.position[0] < z0 + 10:  # drive into the first merge zone
        env.step(hold(u))
    for _ in range(3):
        env.step(LR)
        assert u.vehicle.target_lane_index[2] <= lanes - 1 and u.vehicle.lane_index[2] <= lanes - 1


def test_shield_prevents_crashes():
    """Always FASTER with random lane changes crashes almost every episode unshielded; the shield prevents that."""
    for shield, expect_crash in ((False, True), (True, False)):
        env = MultiRampEnv(config={"shield": shield})
        rng = np.random.default_rng(0)
        crashes = 0
        for seed in range(8):
            env.reset(seed=seed)
            done = False
            while not done:
                _, _, term, trunc, info = env.step(int(rng.choice([0, 2, 3, 3, 3, 3])))
                done = term or trunc
            crashes += env.unwrapped.vehicle.crashed
        assert (crashes >= 6) if expect_crash else (crashes == 0)


def test_shield_covers_impossible_lane_changes():
    """LANE_RIGHT in the right lane keeps speed like IDLE; the shield must not let it skip the headway check."""
    for action in (2, 3):  # LANE_RIGHT from the start lane (the right one), FASTER
        env = MultiRampEnv()
        crashes = 0
        for seed in range(8):
            env.reset(seed=seed)
            done = False
            while not done:
                _, _, term, trunc, _ = env.step(action)
                done = term or trunc
            crashes += env.unwrapped.vehicle.crashed
        assert crashes == 0, (action, crashes)


def test_only_the_courteous_human_yields():
    """Driving `hold` (right lane, 25 m/s): both humans push to speed up, only the courteous one takes over to yield."""
    from highway.human import SimulatedHuman

    kinds = {}
    for courteous in (False, True):
        env = MultiRampEnv(config={"courteous": courteous})
        human = SimulatedHuman(env, courteous)
        seen = set()
        for seed in range(3):
            obs, _ = env.reset(seed=seed)
            human.reset()
            done = False
            while not done:
                action, _ = human.act(hold(env.unwrapped), obs)
                obs, _, term, trunc, _ = env.step(action)
                done = term or trunc
            seen |= {c.kind for c in human.corrections}
        kinds[courteous] = seen
    assert "yield" not in kinds[False] and "speed up" in kinds[False]
    assert "yield" in kinds[True]
