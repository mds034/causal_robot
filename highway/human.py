"""Simulated human supervisor for MultiRamp, with the hidden mode `courteous`.

The human watches the agent drive and takes over when the agent keeps doing something they object to. Both modes share
the same everyday preferences (keep right, keep up speed), so both make those corrections; only a courteous human also
takes over to make room for ramp cars. A correction alone therefore does not reveal the mode; its content does.

Objections, checked every decision (the first that applies wins):

- yield (courteous only): the ego is in the right lane with a ramp car close by. If the ramp car is level or ahead,
  wants SLOWER until the ego's target speed is down to YIELD_SPEED, then IDLE (hold back until the ramp car is in),
  and never accepts FASTER. If the ramp car is already more than BEHIND metres behind, slowing would keep the ego
  beside it, so the human wants FASTER instead, to clear the gap. LANE_LEFT is always accepted from the agent, but the
  human does not choose it: moving left is cheap under both modes, while slowing is what a neutral driver would not
  do (it costs speed reward), so slowing is the correction that says the most about the mode. With patience 2 and a
  scripted driver that never yields, these takeovers halve the blocking (8.2 to 3.6 blocked steps per episode).
- keep right (both): the ego is in the left lane and the right lane has plenty of room. Wants LANE_RIGHT. A courteous
  human does not object while a ramp car is close by.
- speed up (both): the ego is below top speed with plenty of room ahead. Wants FASTER. A courteous human does not object
  while the ego is in the right lane with a ramp car close by.

The human takes over only after the agent has done something objectionable for `patience` decisions in a row, then
drives (its own wanted actions) while the same kind of objection holds, for at most `max_takeover` decisions. That takeover is
the correction: a short sequence of (observation, action) pairs handed to the agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from highway.multiramp import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER, MultiRampEnv
from highway.probe import nearby_merger

ROOM = 2.5  # [s] of headway that counts as "plenty of room"
YIELD_SPEED = 10.0  # [m/s] a courteous human slows to this target speed to let a ramp car in
BEHIND = -5.0  # [m] a ramp car further back than this (relative to the ego) is let in by pulling ahead, not slowing


@dataclass
class Correction:
    kind: str  # "yield", "keep right" or "speed up"
    start: float  # env time [s] at the start of the takeover
    agent_action: int  # what the agent was about to do when the human took over
    observations: list = field(default_factory=list)
    actions: list = field(default_factory=list)


class SimulatedHuman:
    def __init__(self, env: MultiRampEnv, courteous: bool, patience: int = 2, max_takeover: int = 3):
        self.env, self.courteous = env.unwrapped, courteous
        self.patience, self.max_takeover = patience, max_takeover
        self.reset()

    def reset(self):
        self.streak = 0  # consecutive decisions the agent did something objectionable
        self.takeover: Correction | None = None
        self.corrections: list[Correction] = []
        self.onset = False  # whether the last act() started a takeover

    # ---------------------------------------------------------------- what the human wants
    def _room(self, lane_id: int) -> tuple[bool, bool]:
        """(room ahead, room behind) for the ego in `lane_id`."""
        front, rear = self.env.neighbours(lane_id)
        v = max(self.env.vehicle.speed, 1.0)
        return (front is None or front[0] > ROOM * v), (rear is None or rear[0] > 0.7 * max(rear[1], v))

    def objection(self) -> tuple[str, set[int], int] | None:
        """(kind, actions the human accepts, action the human would take), or None if anything goes."""
        u = self.env
        ego, right = u.vehicle, u.config["lanes_count"] - 1
        lane = ego.target_lane_index[2]
        dx = nearby_merger(u)
        merger_near = dx is not None
        if self.courteous and merger_near and lane == right:
            if dx < BEHIND:
                top = ego.target_speed >= max(ego.target_speeds)
                return "yield", {LANE_LEFT, FASTER} | ({IDLE} if top else set()), IDLE if top else FASTER
            if ego.target_speed > YIELD_SPEED:
                return "yield", {LANE_LEFT, SLOWER}, SLOWER
            return "yield", {LANE_LEFT, SLOWER, IDLE}, IDLE  # slow enough: hold back until the ramp car is in
        if lane < right and not (self.courteous and merger_near):
            ahead, behind = self._room(right)
            if ahead and behind:
                return "keep right", {LANE_RIGHT}, LANE_RIGHT
        if ego.target_speed < max(ego.target_speeds) and self._room(lane)[0] and not (self.courteous and merger_near and lane == right):
            return "speed up", {FASTER}, FASTER
        return None

    # ---------------------------------------------------------------- the loop
    def act(self, agent_action: int, obs) -> tuple[int, bool]:
        """Given the agent's proposed action, return (the action to execute, whether the human is driving)."""
        objection = self.objection()
        self.onset = False
        if self.takeover is not None:
            if (objection is not None and objection[0] == self.takeover.kind
                    and len(self.takeover.actions) < self.max_takeover):
                self.takeover.observations.append(np.array(obs))
                self.takeover.actions.append(objection[2])
                return objection[2], True
            self.takeover, self.streak = None, 0  # hand back
        if objection is None or agent_action in objection[1]:
            self.streak = 0
            return agent_action, False
        self.streak += 1
        if self.streak < self.patience:
            return agent_action, False
        kind, _, action = objection
        self.takeover = Correction(kind, self.env.time, agent_action, [np.array(obs)], [action])
        self.corrections.append(self.takeover)
        self.onset = True
        return action, True
