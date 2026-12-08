"""Replay-buffer experiments on the Panda cup-carrying tasks (ArmGrid), compared with Bajcsy et al. 2017.

For each task (laptop, table, cup) and seed:

1. Train once with tabular Q-learning, no human present, `care` hidden and drawn with p = 0.2 per episode.
   The memory agent keeps the replay buffer grouped by the rewards each episode paid; the Q-learning baseline
   is the same agent without the groups (same Q table, same replayed values).
2. Deploy three agents with the human, in both regimes: the Q-learning baseline (ignores corrections, so the
   human has to keep pushing: Bajcsy's impedance condition), the memory agent (follows the buffer group that
   agrees with the pushes), and Bajcsy's online theta update (one run per --alpha).
3. Measure what Bajcsy et al. measured, adapted to the grid: human effort (cells pushed), interaction time
   (here the same count: one pushed cell is one step), and number of separate pushes, and task cost |Phi_task(executed) - Phi_task(desired)| (their footnote 2),
   plus regret under the true objective and whether the robot's own moves after the last push were optimal.
4. Report on the buffer itself: how many groups formed, their purity against the hidden `care`, and how
   often the pushes matched a group.

`--task which` runs the combined scene (whichgrid.py), where the hidden variable is which of the three features
the human cares about (Bajcsy et al. HRI 2018), and adds Bajcsy's one-feature-at-a-time update
('bajcsy-1f') next to the 2017 all-at-once update. Its `care` column holds the hidden preference.

Results go to panda arm/results/<task>_seed<S>_q<Q>_human<N>/ (runs.csv, groups.csv, settings.json).
`plot_arm.py` draws the Bajcsy-style figures from them.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # agents.py and livingroom.py live at the repo root
from agents import MemoryAgent, QLearningAgent  # noqa: E402
from arm_human import ArmHuman  # noqa: E402
from armgrid import TASKS, ArmGrid, ArmOracle  # noqa: E402
from bajcsy import BajcsyAgent  # noqa: E402
from whichgrid import WhichGrid  # noqa: E402

ALL_TASKS = list(TASKS) + ['which']


def make_env(task: str) -> ArmGrid:
    return WhichGrid() if task == 'which' else ArmGrid(task)

Q_EPISODES, HUMAN_EPISODES, ALPHAS = 30000, 50, (0.3,)
ROOT = Path(__file__).parent
CACHE_DIR = ROOT / '.cache'
RESULTS_DIR = ROOT / 'results'
COLUMNS = ('id', 'task', 'seed', 'q_episodes', 'agent', 'care', 'human', 'shoves', 'effort_cells',
           'interaction_steps', 'return', 'optimal', 'regret', 'feature', 'feature_desired', 'feature_cost',
           'adapted', 'reached_goal', 'steps', 'handled', 'group', 'group_care_share', 'group_match',
           'theta_length', 'theta_task', 'theta', 'path')


# --- training ------------------------------------------------------------------------------------------------
def train(task: str, q_episodes: int, seed: int, cache: bool = True) -> tuple[ArmGrid, MemoryAgent]:
    """Train the memory agent (Q-learning plus grouped buffer). Records each training episode's hidden value
    (`care`, or `pref` in the which task) and whether it entered a state with phi > 0, which the agent never
    sees, to grade the grouping."""
    env = make_env(task)
    if task == 'which':
        config = repr(('whichgrid-v1', env.spec, env.weights, env.max_steps, q_episodes, seed))
    else:
        config = repr(('armgrid-v1', task, TASKS[task], env.p_care, env.max_steps, q_episodes, seed))
    path = CACHE_DIR / f'arm-memory-{hashlib.sha1(config.encode()).hexdigest()[:12]}.pkl'
    agent = MemoryAgent(env, seed=seed)
    if cache and path.exists():
        agent.__dict__.update(pickle.loads(path.read_bytes()))
        env.reset()
        return env, agent
    random.seed(seed)  # the env draws `care` from the global RNG
    labels: list[bool] = []
    informative: list[bool] = []
    reset, step = env.reset, env.step

    def recording_reset(care=None):
        pos = reset(care)
        labels.append(env.hidden)
        informative.append(False)
        return pos

    def recording_step(a):
        out = step(a)
        if env.feature(env.pos) > 0:
            informative[-1] = True
        return out

    env.reset, env.step = recording_reset, recording_step
    try:
        agent.train(q_episodes)
    finally:
        del env.reset, env.step
    agent.training_care, agent.training_informative = labels, informative
    if cache:
        CACHE_DIR.mkdir(exist_ok=True)
        keys = ('q', 'experience', 'values', 'groups', 'episode_groups', 'training_care', 'training_informative')
        path.write_bytes(pickle.dumps({k: getattr(agent, k) for k in keys}))
    env.reset()
    return env, agent


def baseline_from(memory: MemoryAgent, env: ArmGrid) -> QLearningAgent:
    # the Q-learning baseline is the memory agent without its groups: same Q table, experience and values
    q = QLearningAgent(env)
    q.q, q.experience, q.values = memory.q, memory.experience, memory.values
    return q


def group_report(memory: MemoryAgent) -> list[dict]:
    """Per group: size, how many episodes had each hidden value (care / not care, or each preference), its
    majority value, and purity. An episode that never entered a phi > 0 state paid the same rewards under
    every value, so nothing could tell them apart; purity is also reported over the informative episodes only."""
    env = memory.env
    rows = []
    for i, g in enumerate(memory.groups):
        eps = [j for j, k in enumerate(memory.episode_groups) if k == i]
        counts = Counter(memory.training_care[j] for j in eps)
        inf = Counter(memory.training_care[j] for j in eps if memory.training_informative[j])
        row = {'group': i, 'episodes': g.episodes}
        row.update({env.hidden_label(v): counts[v] for v in env.hidden_values})
        row['majority'] = env.hidden_label(counts.most_common(1)[0][0]) if counts else ''
        row['purity'] = max(counts.values()) / len(eps) if eps else 0.0
        row.update({f'informative_{env.hidden_label(v)}': inf[v] for v in env.hidden_values})
        row['informative_purity'] = max(inf.values()) / sum(inf.values()) if inf else 1.0
        row['distinct_transitions'] = len(g.transitions)
        rows.append(row)
    return rows


# --- deployment ----------------------------------------------------------------------------------------------
def run_episode(env: ArmGrid, agent, care: bool, human: Optional[ArmHuman]) -> dict:
    env.reset(care)
    agent.reset()
    if human:
        human.reset()
    oracle = ArmOracle(env)
    path, shoves, effort, adapted = [env.pos], 0, 0, True
    while not env.done:
        obs = env.observe()
        a = agent.act(obs)
        push = human.intervene(a) if human else None
        if push:
            origin = env.pos
            env.shove(*push)
            path.extend(walk(env, origin, push))
            shoves, effort = shoves + 1, effort + push[1]
            agent.observe_correction(origin, push[0], push[1], env.pos)
            adapted = True  # judged again from here: are the robot's own moves after the last push optimal?
            continue
        if a not in oracle.optimal_actions():
            adapted = False
        env.step(a)
        path.append(env.pos)
    # the optimal route with the least task feature (ties are common when the human does not care)
    desired = env.plan(env.start, lambda s: env.step_cost(s) + 1e-6 * env.feature(s))
    feature = sum(env.feature(s) for s in path[1:])
    feature_desired = sum(env.feature(s) for s in desired[1:])
    return {
        'shoves': shoves, 'effort_cells': effort,
        'return': env.accrued, 'optimal': env.optimal_return(), 'regret': env.optimal_return() - env.accrued,
        'feature': round(feature, 4), 'feature_desired': round(feature_desired, 4),
        'feature_cost': round(abs(feature - feature_desired), 4),
        'adapted': adapted and env.pos == env.goal, 'reached_goal': env.pos == env.goal, 'steps': env.steps,
        'handled': getattr(agent, 'last_choice', '') if shoves else '',
        'group': getattr(agent, 'chosen', None),
        'theta_length': round(float(agent.theta[0]), 4) if hasattr(agent, 'theta') else '',
        # the weight on the feature the human actually cares about
        'theta_task': round(float(agent.theta[1 + env.true_feature]), 4) if hasattr(agent, 'theta') else '',
        'theta': ' '.join(f'{t:.4f}' for t in agent.theta) if hasattr(agent, 'theta') else '',
        'path': ' '.join(''.join(map(str, s)) for s in path),
    }


def walk(env: ArmGrid, origin, push) -> list:
    out, s = [], origin
    for _ in range(push[1]):
        s = env.move(s, push[0])
        out.append(s)
    return out


def run(task: str, seed: int, q_episodes: int, human_episodes: int, alphas, cache: bool = True):
    env, memory = train(task, q_episodes, seed, cache)
    groups = group_report(memory)
    labels = [env.hidden_label(v) for v in env.hidden_values]
    agents = [('q-learning', baseline_from(memory, env)), ('memory', memory)]
    agents += [(f'bajcsy(a={a:g})', BajcsyAgent(env, alpha=a)) for a in alphas]
    if task == 'which':
        agents += [(f'bajcsy-1f(a={a:g})', BajcsyAgent(env, alpha=a, mode='one')) for a in alphas]
    rows, n = [], 0
    for name, agent in agents:
        for care in env.hidden_values:
            for i in range(human_episodes + 1):
                with_human = i > 0
                human = ArmHuman(env, random.Random(hash_seed(task, seed, name, care, i))) if with_human else None
                row = run_episode(env, agent, care, human)
                n += 1
                g = row['group']
                rows.append({'id': n, 'task': task, 'seed': seed, 'q_episodes': q_episodes, 'agent': name,
                             'care': care, 'human': with_human, **row,
                             'group': '' if g is None else g,
                             # share of the followed group's training episodes that had care (arm tasks), and
                             # that had this episode's hidden value (all tasks)
                             'group_care_share': '' if g is None or 'care' not in groups[g]
                             else round(groups[g]['care'] / groups[g]['episodes'], 4),
                             'group_match': '' if g is None
                             else round(groups[g][env.hidden_label(care)] / groups[g]['episodes'], 4)})
    return rows, groups


def hash_seed(*parts) -> int:
    return int(hashlib.sha1(repr(parts).encode()).hexdigest()[:8], 16)


# --- reporting -----------------------------------------------------------------------------------------------
def summarise(rows: list[dict]) -> list[dict]:
    cells = defaultdict(list)
    for r in rows:
        cells[r['task'], r['agent'], r['care'], r['human']].append(r)
    out = []
    for (task, agent, care, human), rs in cells.items():
        out.append({'task': task, 'agent': agent, 'care': care, 'human': human, 'n': len(rs),
                    'adapted': mean(r['adapted'] for r in rs), 'regret': mean(r['regret'] for r in rs),
                    'effort_cells': mean(r['effort_cells'] for r in rs), 'shoves': mean(r['shoves'] for r in rs),
                    'feature_cost': mean(r['feature_cost'] for r in rs),
                    'reached_goal': mean(r['reached_goal'] for r in rs)})
    return out


def print_summary(summary: list[dict], groups: list[dict], task: str, seed: int) -> None:
    env = make_env(task)
    print(f'\n=== {task} (seed {seed}): {env.spec.description} ===')
    print('replay buffer groups:')
    for g in groups:
        counts = '  '.join(f"{env.hidden_label(v)} {g[env.hidden_label(v)]:5d}" for v in env.hidden_values)
        print(f"  group {g['group']}: {g['episodes']:6d} episodes  {counts}  "
              f"purity {g['purity']:.3f}  informative purity {g['informative_purity']:.3f}")
    print(f"  {'agent':18s} {'regime':9s} {'adapted':>7s} {'regret':>7s} {'effort':>7s} {'shoves':>6s} "
          f"{'feat.cost':>9s}")
    order = {v: i for i, v in enumerate(env.hidden_values)}
    for s in sorted(summary, key=lambda s: (order[s['care']], s['agent'])):
        if not s['human']:
            continue
        regime = env.hidden_label(s['care']).replace('_', ' ')
        print(f"  {s['agent']:18s} {regime:9s} {s['adapted']:7.2f} {s['regret']:7.2f} {s['effort_cells']:7.2f} "
              f"{s['shoves']:6.2f} {s['feature_cost']:9.2f}")


def git_commit() -> str:
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout
        return sha + ('-dirty' if dirty.strip() else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def save(out: Path, rows, groups, settings) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(out / 'groups.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)
    (out / 'settings.json').write_text(json.dumps(settings, indent=2, default=str))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', nargs='+', default=list(TASKS), choices=ALL_TASKS)
    ap.add_argument('--seed', nargs='+', type=int, default=[0])
    ap.add_argument('--episodes', nargs='+', type=int, default=[Q_EPISODES],
                    help='Q-learning training episodes (the replay buffer\'s size); several values sweep it')
    ap.add_argument('--human-episodes', type=int, default=HUMAN_EPISODES)
    ap.add_argument('--alpha', nargs='+', type=float, default=list(ALPHAS), help="Bajcsy's learning rate(s)")
    ap.add_argument('--results-dir', type=Path, default=RESULTS_DIR)
    ap.add_argument('--no-save', action='store_true')
    ap.add_argument('--no-cache', action='store_true')
    args = ap.parse_args(argv)
    for task in args.task:
        for q in args.episodes:
            for seed in args.seed:
                rows, groups = run(task, seed, q, args.human_episodes, args.alpha, cache=not args.no_cache)
                print_summary(summarise(rows), groups, task, seed)
                if args.no_save:
                    continue
                env = make_env(task)
                hidden = ({'hidden': 'pref', 'prefs': env.hidden_values, 'p_pref': 'uniform', 'weights': env.weights,
                           'features': env.feature_names} if task == 'which' else
                          {'hidden': 'care', 'p_care': env.p_care, 'care_weight': env.spec.weight,
                           'feature': env.spec.feature_name})
                settings = {
                    'task': task, 'seed': seed, 'q_episodes': q, 'human_episodes': args.human_episodes,
                    'bajcsy_alphas': args.alpha, **hidden, 'grid': env.size, 'start': env.start, 'goal': env.goal,
                    'max_shove': env.max_shove, 'max_steps': env.max_steps, 'human': ArmHuman.settings(),
                    'groups': groups, 'git_commit': git_commit(),
                    'ran_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                }
                save(args.results_dir / f'{task}_seed{seed}_q{q}_human{args.human_episodes}', rows, groups, settings)


if __name__ == '__main__':
    main()
