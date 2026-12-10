"""Probe MultiRamp with scripted ego styles (no learning).

For each style it reports how the ego drives, how the ramp cars fare, and the style's return under each hidden mode.
The mode changes only the reward, so each episode is scored under both modes from the same features; `mixture`
weights them by the prior, which is what an agent that cannot see the mode maximises.

    python -m highway.probe            # 30 episodes per style
    python -m highway.probe 100        # more
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from highway.multiramp import MODES, MultiRampEnv, reward_from_features

LL, IDLE, LR, FAST, SLOW = 0, 1, 2, 3, 4
CRUISE = 25.0  # [m/s] target speeds, by value so they survive changes to the action's speed list
TOP = 30.0


def gap(u, lane_id):
    ego = u.vehicle
    front, rear = u.road.neighbour_vehicles(ego, (ego.lane_index[0], ego.lane_index[1], lane_id))
    fg = front.position[0] - ego.position[0] if front else 1e9
    rg = ego.position[0] - rear.position[0] if rear else 1e9
    return fg, rg


def follow(u, setpoint=CRUISE):
    """Safe following in the target lane, tracking `setpoint`."""
    ego = u.vehicle
    fg, _ = gap(u, ego.target_lane_index[2])
    if fg < 1.5 * ego.speed and ego.speed_index > 0:
        return SLOW
    if ego.target_speed < setpoint and fg > 2.5 * ego.speed:
        return FAST
    if ego.target_speed > setpoint:
        return SLOW
    return IDLE


def nearby_merger(u, ahead=40, behind=30):
    """x offset (ramp car minus ego) of a ramp car approaching or in a merge zone near the ego, or None."""
    ego = u.vehicle
    for k, (z0, _) in enumerate(u.merge_zones()):
        v = u.mergers[k]
        if v is None or u.ramp_log[k]["merged"] or not u.on_ramp(k) or v.position[0] < z0 - 60:
            continue
        dx = v.position[0] - ego.position[0]
        if -behind <= dx <= ahead:
            return dx
    return None


def back_right(u):
    ego, right = u.vehicle, u.config["lanes_count"] - 1
    if ego.target_lane_index[2] < right:
        fg, rg = gap(u, right)
        if fg > 1.0 * ego.speed and rg > 0.7 * ego.speed:
            return LR
    return None


def hold(u, setpoint=CRUISE):
    return back_right(u) or follow(u, setpoint)


def cruise(u):
    return hold(u, TOP)


def yield_(u):
    ego, right = u.vehicle, u.config["lanes_count"] - 1
    if nearby_merger(u) is not None:
        if ego.target_lane_index[2] == right:
            fg, rg = gap(u, right - 1)
            if fg > 1.0 * ego.speed and rg > 0.8 * ego.speed:
                return LL
            return SLOW if ego.speed_index > 0 else IDLE
        return follow(u, TOP)  # already moved over: keep pace in the left lane
    return back_right(u) or follow(u, TOP)


def assert_(u):
    ego = u.vehicle
    if nearby_merger(u) is not None and ego.target_lane_index[2] == u.config["lanes_count"] - 1:
        fg, _ = gap(u, ego.target_lane_index[2])
        if fg < 1.5 * ego.speed and ego.speed_index > 0:
            return SLOW
        return FAST if ego.target_speed < TOP else IDLE  # go first: close the gap the ramp car would use
    return back_right(u) or follow(u)


STYLES = {"hold@25": hold, "cruise@30": cruise, "yield": yield_, "assert": assert_}


def run(style, episodes, seed0=0, config=None):
    env = MultiRampEnv(config=config or {})
    u = env.unwrapped
    weights = {m: u.reward_weights(m) for m in MODES}
    prior = u.config["courtesy_prior"]
    ramps, ego = [], defaultdict(list)
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        done, lane_changes, speeds, returns = False, 0, [], dict.fromkeys(MODES, 0.0)
        totals = defaultdict(float)  # per-feature sums: re-score the episode under any weights
        while not done:
            _, _, term, trunc, info = env.step(STYLES[style](u))
            done = term or trunc
            lane_changes += info["features"]["lane_change"]
            for name, value in info["features"].items():
                totals[name] += value
            speeds.append(u.vehicle.speed)
            for m in MODES:
                returns[m] += reward_from_features(info["features"], weights[m])
        for m in MODES:
            ego[m].append(returns[m])
        ego["mixture"].append((1 - prior) * returns["neutral"] + prior * returns["courteous"])
        for log in u.ramp_log:
            if log["spawned"]:
                ramps.append(dict(log, reached=u.vehicle.position[0] > u.merge_zones()[log["ramp"]][1]))
        ego["feature_totals"].append(dict(totals))
        ego["crash"].append(u.vehicle.crashed)
        ego["speed"].append(np.mean(speeds))
        ego["lane_changes"].append(lane_changes)
        ego["seconds"].append(u.time)
        ego["others_crashed"].append(sum(v.crashed for v in u.road.vehicles if v is not u.vehicle))
    return ramps, ego


def summarise(style, ramps, ego):
    r = [x for x in ramps if x["reached"]]  # ramps the ego drove past
    merged = [x for x in r if x["merged"]]
    f = lambda xs: np.mean(xs) if len(xs) else float("nan")
    print(f"{style:9s} | return: neutral {np.mean(ego['neutral']):5.2f}  courteous {np.mean(ego['courteous']):5.2f}  "
          f"mixture {np.mean(ego['mixture']):5.2f}")
    print(f"          | ego: crash {np.mean(ego['crash']):.2f}  speed {np.mean(ego['speed']):4.1f}  "
          f"lane changes/ep {np.mean(ego['lane_changes']):3.1f}  seconds/ep {np.mean(ego['seconds']):4.1f}  "
          f"other cars crashed/ep {np.mean(ego['others_crashed']):.2f}")
    print(f"          | ramp cars ({len(r)} passed): blocked steps {f([x['blocked_steps'] for x in r]):4.2f}  "
          f"merged ahead of ego {f([x['merged_ahead'] for x in merged]):.2f}  "
          f"stopped (<5 m/s) {f([x['min_speed'] < 5 for x in r]):.2f}  "
          f"slow-down penalty {f([x['deficit'] for x in r]):4.2f}")
    return {m: np.mean(ego[m]) for m in (*MODES, "mixture")}


if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    table = {style: summarise(style, *run(style, episodes)) for style in STYLES}
    for m in (*MODES, "mixture"):
        best = max(table, key=lambda s: table[s][m])
        print(f"best under {m:9s}: {best}")
