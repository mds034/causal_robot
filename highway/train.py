"""Train a DQN on MultiRamp and evaluate it next to the scripted drivers.

    python -m highway.train mixture     # courtesy sampled with its prior and hidden: the baseline
    python -m highway.train neutral     # always neutral: the oracle for that mode
    python -m highway.train courteous   # always courteous

Runs on one CPU thread at about 120 decisions/s on an M4 (150k steps took 25-40 min, three in parallel). Saves a
checkpoint every `--every` steps, then evaluates each greedily on the probe's seeds, scored under both modes (the
traffic does not depend on the mode, so one episode is scored under both).
"""
from __future__ import annotations

import argparse
import time

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from highway import probe
from highway.multiramp import MultiRampEnv

FORCE = {"mixture": None, "neutral": False, "courteous": True}


class Progress(BaseCallback):
    def __init__(self, out: str, every: int):
        super().__init__()
        self.out, self.every, self.t0 = out, every, time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps % 10_000 == 0:
            eps = self.model.ep_info_buffer
            ret = sum(e["r"] for e in eps) / max(len(eps), 1)
            length = sum(e["l"] for e in eps) / max(len(eps), 1)
            print(f"{self.num_timesteps:7d} steps  {time.time() - self.t0:6.0f} s  eps={self.model.exploration_rate:.2f}"
                  f"  last 100 episodes: return {ret:5.2f}  length {length:4.1f}", flush=True)
        if self.num_timesteps % self.every == 0:
            self.model.save(f"{self.out}_{self.num_timesteps // 1000}k")
        return True


def greedy(model):
    return lambda u: int(model.predict(u.observation_type.observe(), deterministic=True)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(FORCE))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--every", type=int, default=50_000, help="checkpoint interval")
    ap.add_argument("--out", default="models/dqn", help="checkpoint prefix; the mode and step count are appended")
    ap.add_argument("--episodes", type=int, default=100, help="evaluation episodes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)
    out = f"{args.out}_{args.mode}"
    env = MultiRampEnv(config={"courteous": FORCE[args.mode]})
    model = DQN("MlpPolicy", env, policy_kwargs=dict(net_arch=[256, 256]), learning_rate=5e-4, buffer_size=15_000,
                learning_starts=200, batch_size=32, gamma=0.95, train_freq=1, gradient_steps=1,
                target_update_interval=50, exploration_fraction=0.7, seed=args.seed, device="cpu", verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=Progress(out, args.every))
    print(f"trained {args.steps} steps in {(time.time() - t0) / 60:.1f} min", flush=True)
    model.save(f"{out}_{args.steps // 1000}k")

    names = sorted({f"{k // 1000}k" for k in [*range(args.every, args.steps + 1, args.every), args.steps]},
                   key=lambda n: int(n[:-1]))
    print(f"\nevaluation of the {args.mode} agent, {args.episodes} episodes on the probe's seeds (greedy)")
    for name in names:
        probe.STYLES[f"dqn {name}"] = greedy(DQN.load(f"{out}_{name}", device="cpu"))
    for style in [f"dqn {n}" for n in names] + ["cruise@30", "assert", "yield"]:
        probe.summarise(style, *probe.run(style, args.episodes))


if __name__ == "__main__":
    main()
