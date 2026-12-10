"""Evaluate Trustbot and the comparison agents on MultiRamp with the simulated human in the loop.

    python -m highway.evaluate                       # 100 episodes per mode (~10 min on 4 processes)
    python -m highway.evaluate --episodes 20 --methods trustbot trustbot-q ignore   # the rollout variant is ~20x slower

Every method drives seeds 0..N-1 (or from --seed0) once with a neutral human and once with a courteous one; the human takes over as in
highway/human.py. Methods:

- ignore: the baseline (trained with the mode hidden); obeys a takeover while it lasts, then carries on unchanged.
- flip: the baseline until the first correction of any kind, then the courteous-only agent.
- trustbot-q: the posterior over modes from correction steps with the Q-value likelihood, see highway/trustbot.py.
- trustbot: the same with the rollout likelihood (3.5 s per correction step; not in the default set).
- courteous: the courteous-only agent, always (never adapts; the price of courtesy when the human is neutral).
- oracle: the agent trained on the true mode's reward alone (knows the mode from the start).

The defaults for beta, kappa and delta were fitted on held-out seeds 1000-1039 (mean log P(true mode) at the end of
an episode, the baseline driving).
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np

from highway.human import SimulatedHuman
from highway.multiramp import MODES, MultiRampEnv
from highway.trustbot import Trustbot, load_agents

METHODS = ("ignore", "flip", "trustbot-q", "trustbot", "courteous", "oracle")
DEFAULT_METHODS = ("ignore", "flip", "trustbot-q", "courteous", "oracle")


class Fixed:
    """Always the same agent; ignores corrections."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self):
        pass

    def observe(self, env, obs, action, agent_action=None):
        pass

    def act(self, obs):
        return int(self.agent.predict(obs, deterministic=True)[0])

    p_courteous = float("nan")


class Flip(Fixed):
    """The baseline until any correction, then the courteous-only agent."""

    def __init__(self, base, courteous):
        super().__init__(base)
        self.base, self.courteous = base, courteous

    def reset(self):
        self.agent = self.base

    def observe(self, env, obs, action, agent_action=None):
        self.agent = self.courteous

    @property
    def p_courteous(self):
        return float(self.agent is self.courteous)


def make(method: str, agents, courteous: bool, a):
    if method == "ignore":
        return Fixed(agents["mixture"])
    if method == "flip":
        return Flip(agents["mixture"], agents["courteous"])
    if method == "trustbot":
        return Trustbot(agents, beta=a.beta, kappa=a.kappa, delta=a.delta, lapse=a.lapse)
    if method == "trustbot-q":
        return Trustbot(agents, beta=a.beta_q, kappa=a.kappa_q, delta=a.delta_q, lapse=a.lapse_q, likelihood="q")
    if method == "courteous":
        return Fixed(agents["courteous"])
    if method == "oracle":
        return Fixed(agents[MODES[courteous]])
    raise ValueError(method)


def run(job):
    method, courteous, episodes, a = job
    agents = load_agents()
    env = MultiRampEnv(config={"courteous": courteous})
    human, agent = SimulatedHuman(env, courteous), make(method, agents, courteous, a)
    rows = []
    for seed in range(a.seed0, a.seed0 + episodes):
        obs, _ = env.reset(seed=seed)
        human.reset()
        agent.reset()
        done, ret, human_steps, blocked = False, 0.0, 0, 0.0
        while not done:
            proposed = agent.act(obs)
            action, by_human = human.act(proposed, obs)
            if by_human:
                agent.observe(env, obs, action, proposed if human.onset else None)
                human_steps += 1
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            ret += reward
            blocked += info["features"]["blocking"]
        rows.append(dict(ret=ret, corrections=len(human.corrections), human_steps=human_steps, blocked=blocked,
                         p_courteous=agent.p_courteous, crashed=env.unwrapped.vehicle.crashed))
    return method, courteous, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=METHODS)
    ap.add_argument("--beta", type=float, default=0.0, help="rollout likelihood: action term")
    ap.add_argument("--kappa", type=float, default=10.0, help="rollout likelihood: intervention-timing term")
    ap.add_argument("--delta", type=float, default=0.25, help="rollout likelihood: regret threshold")
    ap.add_argument("--lapse", type=float, default=0.0, help="rollout likelihood: chance of an unexplained takeover")
    ap.add_argument("--beta-q", type=float, default=0.3, help="Q-value likelihood: action term")
    ap.add_argument("--kappa-q", type=float, default=10.0, help="Q-value likelihood: intervention-timing term")
    ap.add_argument("--delta-q", type=float, default=1.0, help="Q-value likelihood: regret threshold")
    ap.add_argument("--lapse-q", type=float, default=0.0, help="Q-value likelihood: chance of an unexplained takeover")
    ap.add_argument("--seed0", type=int, default=0, help="first seed (1000+ were used to fit the defaults)")
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()

    jobs = [(m, c, args.episodes, args) for m in args.methods for c in (False, True)]
    t0 = time.time()
    with Pool(args.processes) as pool:
        results = {(m, c): rows for m, c, rows in pool.imap_unordered(run, jobs)}
    print(f"{len(jobs)} runs of {args.episodes} episodes in {(time.time() - t0) / 60:.1f} min\n")

    prior = MultiRampEnv.default_config()["courtesy_prior"]
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
    belief = lambda x: "  - " if np.isnan(x).all() else f"{np.mean(x):.2f}"
    print(f"{'method':11s} | {'neutral human':>13s} {'courteous human':>15s} {'mixture':>7s} | P(c) at end n / c | "
          f"corrections n / c | human-driven steps n / c | blocked steps n / c | crashes")
    for m in args.methods:
        n, c = results[(m, False)], results[(m, True)]
        g = lambda rows, k: np.array([r[k] for r in rows], dtype=float)
        rn, rc = g(n, "ret"), g(c, "ret")
        print(f"{m:11s} | {rn.mean():6.2f}±{se(rn):.2f}   {rc.mean():6.2f}±{se(rc):.2f}    "
              f"{(1 - prior) * rn.mean() + prior * rc.mean():6.2f} | "
              f"{belief(g(n, 'p_courteous'))} / {belief(g(c, 'p_courteous'))}       | "
              f"{g(n, 'corrections').mean():.2f} / {g(c, 'corrections').mean():.2f}       | "
              f"{g(n, 'human_steps').mean():.1f} / {g(c, 'human_steps').mean():.1f}                | "
              f"{g(n, 'blocked').mean():.1f} / {g(c, 'blocked').mean():.1f}          | "
              f"{np.mean(np.r_[g(n, 'crashed'), g(c, 'crashed')]):.2f}")


if __name__ == "__main__":
    main()
