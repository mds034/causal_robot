"""MultiRamp: a straight highway with several on-ramps, and a hidden variable `courteous`.

Road. Each ramp k is laid out like highway-env's merge env: a straight approach lane, a sine-shaped converging lane,
and a parallel merge lane that ends at an obstacle. The merge lane is an extra lane on the highway edge (b_k, c_k),
so ramp cars can change into the right highway lane with MOBIL; it is `forbidden`, so highway cars and the ego
cannot change into it.

Ramp cars. One per ramp, spawned when the ego gets within `spawn_lead` m of the merge zone, placed so that it
reaches the merge zone at about the same time as the ego, offset by Uniform(-merger_offset, +merger_offset) m. A
ramp car merges only when MOBIL finds a safe gap, so an ego alongside it in the right lane keeps it waiting.

Hidden variable. `courteous` (true with probability `courtesy_prior`, hidden from agents) says whether the human
wants the car to make room for ramp cars. It changes only the reward, never the traffic: for a given seed and the
same actions, both values produce the same episode.

Reward. A weighted sum of per-step features (`FEATURES`), with weights per mode (`config["reward_weights"]`):

- speed: forward speed mapped from [20, 30] m/s to [0, 1]
- right_lane: 1 in the right lane, 0 in the left (2 lanes)
- lane_change: 1 if this step changed the target lane
- blocking: 1 if the ego is in the right lane within `blocking_distance` m of a ramp car waiting in its merge zone
- collision: 1 if the ego crashed (the episode then ends)

The modes differ only in the weight on `blocking`. Observation: highway-env's Kinematics (ego and 4 nearest cars),
with tighter normalisation ranges than its default. `info["features"]` holds the step's features; `info["courteous"]`
holds the hidden variable for logging and evaluation only (agents must not read it).
"""
from __future__ import annotations

import numpy as np
from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.lane import LineType, SineLane, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Landmark, Obstacle

W = StraightLane.DEFAULT_WIDTH
AMPLITUDE = 3.25
FEATURES = ("speed", "right_lane", "lane_change", "blocking", "collision")
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = range(5)  # DiscreteMetaAction
MODES = ("neutral", "courteous")


def reward_from_features(features: dict[str, float], weights: dict[str, float]) -> float:
    return float(sum(weights.get(name, 0.0) * value for name, value in features.items()))


class StraightHighwayRoad(Road):
    """Road whose highway lanes are found by lateral position, ignoring segment boundaries.

    highway-env's default neighbour search stops at segment ends, and its 'connected lanes' option links a ramp's
    converging lane to highway lane 0. On a straight highway along x, lane i is the band |y - i*W| <= W/2 + 1, and
    neighbours are ordered by x. Ramp and merge lanes use the default search.
    """

    def __init__(self, *args, highway_edges: set, lanes: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.highway_edges, self.lanes = highway_edges, lanes

    def neighbour_vehicles(self, vehicle, lane_index=None):
        lane_index = lane_index or vehicle.lane_index
        if not lane_index:
            return None, None
        if lane_index[:2] not in self.highway_edges or lane_index[2] >= self.lanes:
            return super().neighbour_vehicles(vehicle, lane_index)
        y0, x = lane_index[2] * W, vehicle.position[0]
        front = rear = None
        for v in self.vehicles + self.objects:
            if v is vehicle or isinstance(v, Landmark) or abs(v.position[1] - y0) > W / 2 + 1:
                continue
            if v.position[0] >= x:
                if front is None or v.position[0] < front.position[0]:
                    front = v
            elif rear is None or v.position[0] > rear.position[0]:
                rear = v
        return front, rear


class RampCar(IDMVehicle):
    """IDM/MOBIL ramp car that can still merge after stopping at the end of its ramp.

    In highway-env a stopped IDM car never changes lane (MOBIL is skipped below 1 m/s, and the reversing recovery
    is commented out), and while changing lane it brakes for the obstacle still ahead in its old lane, so a ramp
    car that stops waits forever. Here MOBIL also runs when stopped, and once a lane change has started the car
    follows the target lane's traffic only. MOBIL's safety check (no hard braking imposed on the new follower) is
    unchanged, so it still waits for a safe gap.
    """

    def change_lane_policy(self) -> None:
        if self.lane_index != self.target_lane_index:
            return super().change_lane_policy()
        if not utils.do_every(self.LANE_CHANGE_DELAY, self.timer):
            return
        self.timer = 0
        for lane_index in self.road.network.side_lanes(self.lane_index):
            if self.road.network.get_lane(lane_index).is_reachable_from(self.position) and self.mobil(lane_index):
                self.target_lane_index = lane_index

    def act(self, action=None):
        if self.crashed:
            return
        self.follow_road()
        if self.enable_lane_change:
            self.change_lane_policy()
        steering = float(np.clip(self.steering_control(self.target_lane_index), -self.MAX_STEERING_ANGLE,
                                 self.MAX_STEERING_ANGLE))
        lane = self.target_lane_index if self.lane_index != self.target_lane_index else self.lane_index
        front, rear = self.road.neighbour_vehicles(self, lane)
        acceleration = self.acceleration(ego_vehicle=self, front_vehicle=front, rear_vehicle=rear)
        acceleration = float(np.clip(acceleration, -self.ACC_MAX, self.ACC_MAX))
        Vehicle.act(self, {"steering": steering, "acceleration": acceleration})  # skip ControlledVehicle.act


class MultiRampEnv(AbstractEnv):
    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        cfg.update({
            # Kinematics with tighter scaling than highway-env's default (x +-200 m, vx +-80 m/s): a closing gap and
            # relative speed then move the inputs 2-4x more, which halved the DQN's crash rate. The ego's own row is
            # absolute, so vx must still cover its 5-30 m/s.
            "observation": {"type": "Kinematics",
                            "features_range": {"x": [-100, 100], "y": [-8, 8], "vx": [-30, 30], "vy": [-10, 10]}},
            # Speeds down to 5 m/s, so the ego can slow enough to let a ramp car in (with a 15 m/s floor, slowing only
            # kept the ego beside it for longer).
            "action": {"type": "DiscreteMetaAction", "target_speeds": [5, 10, 15, 20, 25, 30]},
            "simulation_frequency": 10,
            "policy_frequency": 1,
            "lanes_count": 2,
            "ramps": 3,
            "lead_in": 300,  # [m] highway before the first merge zone
            "ramp_before": 100,  # [m] straight approach of each ramp
            "ramp_converge": 80,  # [m] sine section
            "merge_length": 80,  # [m] parallel merge lane
            "between": 220,  # [m] plain highway between one merge zone's end and the next one's start
            "after": 150,  # [m] after the last merge zone
            "ego_speed": 25.0,
            # highway cars spawned around the ego at reset. Dense enough that a ramp car the ego does not let in
            # waits for a queue, which is what makes one yield decision matter (about 2.75 blocked steps).
            "traffic_count": 14,
            "traffic_speed": [23.0, 27.0],
            "merger_speed": [23.0, 27.0],  # ramp cars' initial and target speed
            "merger_offset": 25.0,  # [m] +/- where the ramp car is relative to the ego when both reach the zone
            "spawn_lead": 160.0,  # [m] spawn a ramp's car when the ego is this far before its merge zone
            "blocking_distance": 15.0,  # [m] ego within this of a waiting ramp car, in the right lane, blocks it
            "duration": 120,  # [s]
            "shield": True,  # override unsafe actions (see `shield`)
            "courtesy_prior": 0.2,  # P(courteous)
            "courteous": None,  # None: sample each episode; True/False: force it
            "reward_weights": {
                # chosen with highway/probe.py: scripted cruising is best under neutral and under the
                # prior-weighted mixture, scripted yielding is best under courteous. Collision is -10 (not -1):
                # at -1 a DQN learned to drive at 30 m/s and crash in half its episodes, since crashing also ends
                # the episode's blocking penalties.
                "neutral": {"speed": 0.5, "right_lane": 0.1, "lane_change": -0.2, "blocking": 0.0,
                            "collision": -10.0},
                "courteous": {"speed": 0.5, "right_lane": 0.1, "lane_change": -0.2, "blocking": -1.5,
                              "collision": -10.0},
            },
        })
        return cfg

    # ---------------------------------------------------------------- episode
    def _reset(self) -> None:
        draw = self.np_random.uniform()  # always drawn, so forcing `courteous` leaves the traffic unchanged
        forced = self.config["courteous"]
        self.courteous = bool(draw < self.config["courtesy_prior"]) if forced is None else bool(forced)
        self._make_road()
        self._make_vehicles()
        self.ramp_log = [dict(ramp=k, spawned=False) for k in range(self.config["ramps"])]
        self.mergers = [None] * self.config["ramps"]
        self._lane_before = self.vehicle.target_lane_index[2]

    @property
    def mode(self) -> str:
        return "courteous" if self.courteous else "neutral"

    def merge_zones(self) -> list[tuple[float, float]]:
        c = self.config
        starts = [c["lead_in"] + k * (c["merge_length"] + c["between"]) for k in range(c["ramps"])]
        return [(s, s + c["merge_length"]) for s in starts]

    @property
    def end_x(self) -> float:
        return self.merge_zones()[-1][1] + self.config["after"]

    def _make_road(self) -> None:
        c, lanes = self.config, self.config["lanes_count"]
        net, zones = RoadNetwork(), self.merge_zones()
        # highway: h0 -> b0 -> c0 -> b1 -> c1 ... -> end, split at every merge zone
        xs = [0.0] + [x for zone in zones for x in zone] + [self.end_x]
        nodes = ["h0"] + [n for k in range(len(zones)) for n in (f"b{k}", f"c{k}")] + ["end"]
        highway_edges = set()
        for (x0, x1), (n0, n1) in zip(zip(xs, xs[1:]), zip(nodes, nodes[1:])):
            RoadNetwork.straight_road_network(lanes, start=x0, length=x1 - x0, nodes_str=(n0, n1), net=net,
                                              speed_limit=30)
            highway_edges.add((n0, n1))
        cont, striped = LineType.CONTINUOUS_LINE, LineType.STRIPED
        y_merge, y_approach = lanes * W, lanes * W + 2 * AMPLITUDE
        self.ramp_lanes = []
        for k, (z0, z1) in enumerate(zones):
            x_conv = z0 - c["ramp_converge"]
            x_start = x_conv - c["ramp_before"]
            approach = StraightLane([x_start, y_approach], [x_conv, y_approach], line_types=[cont, cont],
                                    forbidden=True, speed_limit=30)
            converge = SineLane(approach.position(c["ramp_before"], -AMPLITUDE), [z0, y_merge + AMPLITUDE],
                                AMPLITUDE, 2 * np.pi / (2 * c["ramp_converge"]), np.pi / 2,
                                line_types=[cont, cont], forbidden=True, speed_limit=30)
            merge = StraightLane([z0, y_merge], [z1, y_merge], line_types=[striped, cont], forbidden=True,
                                 speed_limit=30)
            net.add_lane(f"j{k}", f"k{k}", approach)
            net.add_lane(f"k{k}", f"b{k}", converge)
            net.add_lane(f"b{k}", f"c{k}", merge)  # index `lanes` on the highway edge: a side lane of the right lane
            self.ramp_lanes.append({(f"j{k}", f"k{k}", 0), (f"k{k}", f"b{k}", 0), (f"b{k}", f"c{k}", lanes)})
        self.road = StraightHighwayRoad(network=net, np_random=self.np_random,
                                        record_history=self.config["show_trajectories"],
                                        highway_edges=highway_edges, lanes=lanes)
        for _, z1 in zones:
            self.road.objects.append(Obstacle(self.road, [z1, y_merge]))

    def _make_vehicles(self) -> None:
        c, lanes, road = self.config, self.config["lanes_count"], self.road
        ego_lane = road.network.get_lane(("h0", "b0", lanes - 1))
        ego = self.action_type.vehicle_class(road, ego_lane.position(30.0, 0.0), speed=c["ego_speed"])
        road.vehicles.append(ego)
        self.controlled_vehicles = [ego]
        taken = {i: [30.0] if i == lanes - 1 else [] for i in range(lanes)}
        for _ in range(c["traffic_count"]):
            for _ in range(20):
                i, x = int(self.np_random.integers(lanes)), float(self.np_random.uniform(0, 330))
                if all(abs(x - p) > 20 for p in taken[i]):
                    speed = float(self.np_random.uniform(*c["traffic_speed"]))
                    v = IDMVehicle(road, road.network.get_lane(("h0", "b0", i)).position(x, 0), speed=speed,
                                   target_speed=speed)
                    v.randomize_behavior()
                    road.vehicles.append(v)
                    taken[i].append(x)
                    break

    # ---------------------------------------------------------------- ramp cars
    def _spawn_mergers(self) -> None:
        c, ego = self.config, self.vehicle
        for k, (z0, _) in enumerate(self.merge_zones()):
            if self.ramp_log[k]["spawned"] or ego.position[0] < z0 - c["spawn_lead"]:
                continue
            speed = float(self.np_random.uniform(*c["merger_speed"]))
            offset = float(self.np_random.uniform(-c["merger_offset"], c["merger_offset"]))
            t_arrive = max(z0 - ego.position[0], 0.0) / max(ego.speed, 1.0)
            x = z0 + offset - speed * t_arrive  # where the ramp car must start (ramp lanes run along x)
            x_conv, x_start = z0 - c["ramp_converge"], z0 - c["ramp_converge"] - c["ramp_before"]
            x = float(np.clip(x, x_start + 5, z0 - 5))
            index = (f"j{k}", f"k{k}", 0) if x < x_conv else (f"k{k}", f"b{k}", 0)
            lane = self.road.network.get_lane(index)
            s = lane.local_coordinates(np.array([x, 0.0]))[0]
            v = RampCar(self.road, lane.position(s, 0), heading=lane.heading_at(s), speed=speed,
                        target_lane_index=index, target_speed=speed)
            v.lane_index = index
            self.road.vehicles.append(v)
            self.mergers[k] = v
            self.ramp_log[k].update(spawned=True, offset=offset, merger_speed=speed, merged=False,
                                    merged_ahead=None, min_speed=speed, steps_on_ramp=0, deficit=0.0,
                                    blocked_steps=0)

    def on_ramp(self, k: int) -> bool:
        v = self.mergers[k]
        return v is not None and (v.lane_index in self.ramp_lanes[k] or v.target_lane_index in self.ramp_lanes[k])

    def waiting_in_zone(self, k: int) -> bool:
        # ramp car k is in its merge zone and has not started merging
        v, lanes = self.mergers[k], self.config["lanes_count"]
        zone = (f"b{k}", f"c{k}", lanes)
        return v is not None and v.lane_index == zone and v.target_lane_index == zone

    def blocks(self, k: int) -> bool:
        # the ego is in the right lane, within `blocking_distance` of ramp car k waiting in its merge zone
        ego, v = self.vehicle, self.mergers[k]
        return (self.waiting_in_zone(k) and ego.lane_index[2] == self.config["lanes_count"] - 1
                and abs(v.position[0] - ego.position[0]) < self.config["blocking_distance"])

    def blocking(self) -> bool:
        return any(self.blocks(k) for k in range(len(self.mergers)))

    def _track_mergers(self) -> None:
        ego = self.vehicle
        for k, v in enumerate(self.mergers):
            log = self.ramp_log[k]
            if v is None or log["merged"]:
                continue
            if self.on_ramp(k):
                log["steps_on_ramp"] += 1
                log["min_speed"] = min(log["min_speed"], v.speed)
                log["deficit"] += (v.target_speed - v.speed) / v.target_speed
                log["blocked_steps"] += self.blocks(k)
            else:
                log["merged"] = True
                log["merged_ahead"] = bool(v.position[0] > ego.position[0])

    # ---------------------------------------------------------------- safety shield
    def neighbours(self, lane_id: int):
        """Nearest car ahead and behind the ego in highway lane `lane_id`, as (distance [m], speed) or None. A ramp car
        changing into that lane counts as already in it."""
        ego = self.vehicle
        cands = [v for v in self.road.neighbour_vehicles(ego, (ego.lane_index[0], ego.lane_index[1], lane_id)) if v]
        cands += [v for v in self.mergers if v is not None and not v.crashed
                  and v.target_lane_index[2] == lane_id and v.lane_index != v.target_lane_index]
        front = [(v.position[0] - ego.position[0], v.speed) for v in cands if v.position[0] >= ego.position[0]]
        rear = [(ego.position[0] - v.position[0], v.speed) for v in cands if v.position[0] < ego.position[0]]
        return min(front, default=None), min(rear, default=None)

    def _room_ahead(self, lane_id: int, headway: float) -> bool:
        front = self.neighbours(lane_id)[0]
        if front is None:
            return True
        v = self.vehicle.speed
        # SLOWER lowers the target speed by only 5 m/s per decision, so a fast-closing car needs extra room
        return front[0] >= headway * v + 2.0 * max(v - front[1], 0.0)

    def shield(self, action: int) -> int:
        """A fixed low-level safety rule, like adaptive cruise control; the policy still picks lanes and speeds.

        - LANE_LEFT/RIGHT is refused unless the new lane has 1 s of headway ahead, and the car behind would have
          0.7 s of headway (plus room for any speed difference).
        - Without 1.5 s of headway ahead (plus room to shed the speed difference) in the ego's target lane, anything
          but an allowed lane change becomes SLOWER.
        Without the shield, every DQN crash examined was an avoidable rear-ending, and crash luck swamped the
        difference between agents. The scripted drivers in highway/probe.py never trigger it.
        """
        ego, lanes = self.vehicle, self.config["lanes_count"]
        v, lane = ego.speed, ego.target_lane_index[2]
        if action in (LANE_LEFT, LANE_RIGHT):
            to = lane + (1 if action == LANE_RIGHT else -1)
            if 0 <= to < lanes:
                rear = self.neighbours(to)[1]
                rear_ok = rear is None or rear[0] >= 0.7 * rear[1] + 1.5 * max(rear[1] - v, 0.0)
                if rear_ok and self._room_ahead(to, 1.0):
                    return action
            # refused, or no such lane (a no-op that keeps speed: it must still pass the headway check below, or a
            # policy learns to use it to dodge the shield, which DQNs did)
            action = IDLE
        if not self._room_ahead(lane, 1.5):
            return SLOWER
        return action

    def step(self, action):
        self._spawn_mergers()
        self._lane_before = self.vehicle.target_lane_index[2]
        applied = self.shield(int(action)) if self.config["shield"] else int(action)
        obs, reward, terminated, truncated, info = super().step(applied)
        self._track_mergers()
        info.update(action=applied, shielded=applied != int(action))
        return obs, reward, terminated, truncated, info

    # ---------------------------------------------------------------- reward / termination
    def features(self) -> dict[str, float]:
        ego, lanes = self.vehicle, self.config["lanes_count"]
        speed = ego.speed * np.cos(ego.heading)
        return {
            # [10, 30], not [20, 30]: dense traffic holds the ego near 20 m/s, where a narrower range made slowing
            # down free, so a neutral driver had no reason not to yield
            "speed": float(np.clip(utils.lmap(speed, [10, 30], [0, 1]), 0, 1)),
            "right_lane": ego.target_lane_index[2] / max(lanes - 1, 1),
            "lane_change": float(ego.target_lane_index[2] != self._lane_before),
            "blocking": float(self.blocking()),
            "collision": float(ego.crashed),
        }

    def reward_weights(self, mode: str | None = None) -> dict[str, float]:
        return self.config["reward_weights"][mode or self.mode]

    def _rewards(self, action) -> dict[str, float]:
        return self.features()

    def _reward(self, action) -> float:
        return reward_from_features(self.features(), self.reward_weights())

    def _info(self, obs, action=None) -> dict:
        info = super()._info(obs, action)
        info["features"] = info.pop("rewards")
        info["courteous"] = self.courteous  # for logging and evaluation only: hidden from agents
        return info

    def _is_terminated(self) -> bool:
        return self.vehicle.crashed or self.vehicle.position[0] > self.end_x - 30

    def _is_truncated(self) -> bool:
        return self.time >= self.config["duration"]
