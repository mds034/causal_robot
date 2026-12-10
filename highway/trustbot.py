"""Trustbot on MultiRamp: infer the hidden mode from human corrections, then drive for it.

Belief. A posterior over the modes, starting at the prior. Every action the human takes while driving (a correction
step) is scored under each mode z by how close to optimal it is for z, with a Boltzmann model:

    P(a_h | s, z) = softmax(beta * G_z(s, .))[a_h],   P(z | corrections) ∝ P(z) * prod P(a_h | s, z).

At the first step of a takeover there is a second piece of evidence: the human chose to step in while the agent was
about to do a_agent. A human steps in when the agent's action is bad for them, so

    P(intervene | s, a_agent, z) = lapse + (1 - lapse) * sigmoid(kappa * (regret_z - delta)),
    regret_z = max_a G_z(s, a) - G_z(s, a_agent).

The lapse rate says the human sometimes steps in for reasons the model misses. Without it, one correction of an
action that mode z's agent rates as optimal is near-impossible under z: when Trustbot drives with the courteous agent,
which is a little slow, every "speed up" from a courteous human swung the belief back to neutral (about -4 each).

This is what separates the modes in MultiRamp: what the human does during a takeover adds little evidence, but
*when* they step in (the agent is about to sit beside a waiting ramp car) is explained only by the courteous reward. Moments without a correction are not used as evidence.

Two ways to get G_z:

- "rollout" (default): copy the simulator, take each action, then follow each agent in the library (baseline,
  neutral-only, courteous-only) for `horizon` decisions; G_z is the best of those returns under mode z's reward
  (generalised policy improvement). The continuous-state version of LivingRoom's "trajectories that contain the
  correction and could be optimal". Every rollout is scored under both modes, so where the modes' rewards agree
  (no ramp car near) a correction is no evidence either way. About 3.5 s per scored step on an M4; with beta 0 only
  takeover onsets are scored.
- "q": the Q-network of the DQN trained on z's reward alone. Cheap, and the timing evidence works with it, but a mode's
  own agent rates its own actions as optimal: once Trustbot drives with the courteous agent, a courteous human's
  "speed up" corrections count strongly against courteous (see the README).

Policy. The baseline (trained with the mode hidden) while P(courteous) <= `threshold`, the courteous-only agent
above it. The belief can move back if later corrections point to neutral.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from stable_baselines3 import DQN

from highway.multiramp import MODES, MultiRampEnv, reward_from_features

MODEL_DIR = "models/dense"
N_ACTIONS = 5


def q_values(model: DQN, obs) -> np.ndarray:
    with torch.no_grad():
        return model.q_net(model.policy.obs_to_tensor(np.asarray(obs))[0])[0].numpy()


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def load_agents(prefix: str = MODEL_DIR, steps: str = "150k") -> dict[str, DQN]:
    """The baseline ("mixture") and the per-mode agents."""
    return {k: DQN.load(f"{prefix}_{k}_{steps}", device="cpu") for k in ("mixture", *MODES)}


def rollout_returns(env: MultiRampEnv, policies: list[DQN], horizon: int = 8, gamma: float = 0.95) -> np.ndarray:
    """G_z(s, a) = max over `policies` of the discounted return of mode z's reward from taking `a`, then following the
    policy, for `horizon` decisions (generalised policy improvement over a library of behaviours). Each rollout is
    scored under every mode (the modes differ only in reward). Returns an array (modes in MODES order) x actions."""
    weights = [env.reward_weights(z) for z in MODES]
    out = np.full((len(MODES), N_ACTIONS), -np.inf)
    for a in range(N_ACTIONS):
        for policy in policies:
            sim, action, g = copy.deepcopy(env), a, np.zeros(len(MODES))
            for t in range(horizon):
                obs, _, term, trunc, info = sim.step(action)
                g += [gamma ** t * reward_from_features(info["features"], w) for w in weights]
                if term or trunc:
                    break
                action = int(policy.predict(obs, deterministic=True)[0])
            out[:, a] = np.maximum(out[:, a], g)
    return out


class Trustbot:
    def __init__(self, agents: dict[str, DQN], prior: float = 0.2, beta: float = 3.0, kappa: float = 3.0,
                 delta: float = 0.5, lapse: float = 0.0, threshold: float = 0.5, likelihood: str = "rollout",
                 horizon: int = 8):
        self.agents, self.beta, self.kappa, self.delta, self.threshold = agents, beta, kappa, delta, threshold
        self.lapse = lapse
        self.likelihood, self.horizon = likelihood, horizon
        self.log_prior = np.log([1 - prior, prior])  # order of MODES: neutral, courteous
        self.reset()

    def reset(self):
        self.log_post = self.log_prior.copy()

    def scores(self, env: MultiRampEnv, obs) -> np.ndarray:
        """G_z(s, a) for each mode (rows, in MODES order) and action (columns)."""
        if self.likelihood == "q":
            return np.array([q_values(self.agents[z], obs) for z in MODES])
        return rollout_returns(env.unwrapped, list(self.agents.values()), self.horizon)

    def evidence(self, scores: np.ndarray, action: int, agent_action: int | None = None) -> np.ndarray:
        """log P(human's action [, intervening against agent_action] | s, z) for each mode."""
        ev = np.array([log_softmax(self.beta * row)[action] for row in scores])
        if agent_action is not None:
            regret = scores.max(axis=1) - scores[:, agent_action]
            log_p = -np.logaddexp(0.0, -self.kappa * (regret - self.delta))  # log sigmoid
            if self.lapse > 0:
                log_p = np.logaddexp(np.log(self.lapse), np.log1p(-self.lapse) + log_p)
            ev += log_p
        return ev

    def observe(self, env: MultiRampEnv, obs, human_action: int, agent_action: int | None = None):
        """Update the belief with one correction step; call it before the env executes the human's action. Pass
        `agent_action` (what the agent was about to do) on the first step of a takeover."""
        if self.beta == 0 and agent_action is None:
            return  # with beta 0 only takeover onsets carry evidence: skip the (slow) scoring
        self.log_post = self.log_post + self.evidence(self.scores(env, obs), human_action, agent_action)
        self.log_post -= np.logaddexp.reduce(self.log_post)

    @property
    def p_courteous(self) -> float:
        return float(np.exp(self.log_post[1]))

    def act(self, obs) -> int:
        agent = self.agents["courteous"] if self.p_courteous > self.threshold else self.agents["mixture"]
        return int(agent.predict(obs, deterministic=True)[0])
