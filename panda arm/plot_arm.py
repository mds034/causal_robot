"""Figures for the arm experiments, in the style of Bajcsy et al. 2017 Figs. 4 and 5.

    uv run python "panda arm/plot_arm.py"     # reads panda arm/results/*/runs.csv, writes panda arm/results/figures/

- comparison.png: the care regime with the human (the paper's setting: the robot starts with the wrong
  objective). Per task and agent: human effort (cells pushed), regret under the true objective, and
  |Phi_task(executed) - Phi_task(desired)| (the paper's cost measure). Bars are means over seeds; error bars
  are the standard error across seeds.
- buffer_size.png: the memory agent against the size of its replay buffer (Q-learning training episodes):
  how often it ends up on the true optimum after being corrected, and how many groups the buffer formed.
- which.png: the which-feature task (whichgrid.py), where the hidden variable is which feature the human
  cares about. Per preference and agent, the same four measures; includes Bajcsy's one-feature-at-a-time
  update (Bajcsy et al. HRI 2018) next to the 2017 all-at-once update.
- summary.csv: the numbers behind all three.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent / 'results'
TASK_ORDER = ['cup', 'table', 'laptop']  # the paper's Task 1, 2, 3
TASK_LABEL = {'cup': 'Cup (tilt)', 'table': 'Table (height)', 'laptop': 'Laptop (distance)'}
# categorical slots in fixed order (reference palette, light mode)
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'


def load(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.glob('*/runs.csv')):
        for r in csv.DictReader(open(f)):
            for k in ('seed', 'q_episodes', 'shoves', 'effort_cells'):
                r[k] = int(r[k])
            for k in ('regret', 'feature_cost'):
                r[k] = float(r[k])
            r['hidden'] = r['care']  # 'True'/'False', or the preference in the which task
            r['care'] = r['care'] == 'True' or r['task'] == 'which'  # in the which task the human always cares
            for k in ('human', 'adapted'):
                r[k] = r[k] == 'True'
            rows.append(r)
    groups = {}
    for f in sorted(root.glob('*/groups.csv')):
        task, seed, q, _ = f.parent.name.split('_')
        groups[task, int(seed[4:]), int(q[1:])] = list(csv.DictReader(open(f)))
    return rows, groups


def agent_order(agents) -> list[str]:
    fixed = ['q-learning', 'memory']
    return fixed + sorted(a for a in agents if a not in fixed)


def agent_label(a: str) -> str:
    return {'q-learning': 'Q-learning (ignores pushes)', 'memory': 'Memory (grouped buffer)'}.get(
        a, a.replace('bajcsy-1f(a=', 'Bajcsy one-feature α=').replace('bajcsy(a=', 'Bajcsy α=').rstrip(')'))


def per_seed_means(rows, key, metric):
    cells = defaultdict(list)
    for r in rows:
        cells[key(r) + (r['seed'],)].append(r[metric])
    by = defaultdict(list)
    for k, v in cells.items():
        by[k[:-1]].append(mean(v))
    return {k: (mean(v), stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0.0, len(v)) for k, v in by.items()}


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def comparison(rows, out: Path, q_episodes: int) -> list[dict]:
    rows = [r for r in rows if r['care'] and r['human'] and r['q_episodes'] == q_episodes]
    agents = agent_order({r['agent'] for r in rows})
    tasks = [t for t in TASK_ORDER if any(r['task'] == t for r in rows)]
    metrics = [('effort_cells', 'Human effort (cells pushed)'), ('regret', 'Regret under true objective'),
               ('feature_cost', '|Φ_task − Φ_task(desired)|'), ('adapted', 'Optimal after last push (rate)')]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8))
    width = 0.8 / len(agents)
    summary = []
    for ax, (metric, title) in zip(axes, metrics):
        stats = per_seed_means(rows, lambda r: (r['task'], r['agent']), metric)
        for i, a in enumerate(agents):
            xs = [t_i + (i - (len(agents) - 1) / 2) * width for t_i in range(len(tasks))]
            ms = [stats[t, a][0] for t in tasks]
            es = [stats[t, a][1] for t in tasks]
            ax.bar(xs, ms, width * 0.9, color=SERIES[i], label=agent_label(a), edgecolor='white', linewidth=1)
            ax.errorbar(xs, ms, yerr=es, fmt='none', ecolor=TEXT2, elinewidth=1, capsize=2)
            for t in tasks:
                summary.append({'figure': 'comparison', 'task': t, 'agent': a, 'metric': metric,
                                'mean': round(stats[t, a][0], 4), 'se': round(stats[t, a][1], 4),
                                'seeds': stats[t, a][2]})
        ax.set_xticks(range(len(tasks)), [TASK_LABEL[t] for t in tasks], fontsize=8)
        ax.set_title(title, fontsize=10, color=TEXT, loc='left')
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(agents), frameon=False, fontsize=9)
    seeds = sorted({r['seed'] for r in rows})
    fig.suptitle(f'Human cares about the task feature: robot starts wrong ({q_episodes} training episodes, '
                 f'{len(seeds)} seeds)', fontsize=11, color=TEXT, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)
    return summary


def which(rows, out: Path, q_episodes: int) -> list[dict]:
    rows = [r for r in rows if r['task'] == 'which' and r['human'] and r['q_episodes'] == q_episodes]
    if not rows:
        return []
    agents = agent_order({r['agent'] for r in rows})
    prefs = [p for p in TASK_ORDER if any(r['hidden'] == p for r in rows)]
    metrics = [('effort_cells', 'Human effort (cells pushed)'), ('regret', 'Regret under true objective'),
               ('feature_cost', '|Φ_true − Φ_true(desired)|'), ('adapted', 'Optimal after last push (rate)')]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4.2))
    width = 0.8 / len(agents)
    summary = []
    for ax, (metric, title) in zip(axes, metrics):
        stats = per_seed_means(rows, lambda r: (r['hidden'], r['agent']), metric)
        for i, a in enumerate(agents):
            xs = [p_i + (i - (len(agents) - 1) / 2) * width for p_i in range(len(prefs))]
            ms = [stats[p, a][0] for p in prefs]
            es = [stats[p, a][1] for p in prefs]
            ax.bar(xs, ms, width * 0.9, color=SERIES[i], label=agent_label(a), edgecolor='white', linewidth=1)
            ax.errorbar(xs, ms, yerr=es, fmt='none', ecolor=TEXT2, elinewidth=1, capsize=2)
            for p in prefs:
                summary.append({'figure': 'which', 'task': f'which:{p}', 'agent': a, 'metric': metric,
                                'mean': round(stats[p, a][0], 4), 'se': round(stats[p, a][1], 4),
                                'seeds': stats[p, a][2]})
        ax.set_xticks(range(len(prefs)), [TASK_LABEL[p] for p in prefs], fontsize=8)
        ax.set_title(title, fontsize=10, color=TEXT, loc='left')
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(len(agents), 4), frameon=False, fontsize=9)
    seeds = sorted({r['seed'] for r in rows})
    fig.suptitle(f'Which feature does the human care about? (hidden, uniform; {q_episodes} training episodes, '
                 f'{len(seeds)} seeds)', fontsize=11, color=TEXT, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out / 'which.png', dpi=160)
    plt.close(fig)
    return summary


def buffer_size(rows, groups, out: Path) -> list[dict]:
    rows = [r for r in rows if r['agent'] == 'memory' and r['care'] and r['human']]
    sizes = sorted({r['q_episodes'] for r in rows})
    if len(sizes) < 2:
        return []
    tasks = [t for t in TASK_ORDER if any(r['task'] == t for r in rows)]
    adapted = per_seed_means(rows, lambda r: (r['task'], r['q_episodes']), 'adapted')
    effort = per_seed_means(rows, lambda r: (r['task'], r['q_episodes']), 'effort_cells')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    summary = []
    for i, t in enumerate(tasks):
        xs = [q for q in sizes if (t, q) in adapted]
        for ax, stats in ((axes[0], adapted), (axes[1], effort)):
            ms = [stats[t, q][0] for q in xs]
            es = [stats[t, q][1] for q in xs]
            ax.errorbar(xs, ms, yerr=es, color=SERIES[i], linewidth=2, marker='o', markersize=5, capsize=2,
                        label=TASK_LABEL[t])
        ng = defaultdict(list)
        for (task, seed, q), gs in groups.items():
            if task == t:
                ng[q].append(len(gs))
        qs = [q for q in xs if q in ng]
        axes[2].plot(qs, [mean(ng[q]) for q in qs], color=SERIES[i], linewidth=2, marker='o', markersize=5,
                     label=TASK_LABEL[t])
        for q in xs:
            summary.append({'figure': 'buffer_size', 'task': t, 'agent': 'memory', 'metric': f'adapted@{q}',
                            'mean': round(adapted[t, q][0], 4), 'se': round(adapted[t, q][1], 4),
                            'seeds': adapted[t, q][2]})
            summary.append({'figure': 'buffer_size', 'task': t, 'agent': 'memory', 'metric': f'groups@{q}',
                            'mean': mean(ng[q]) if q in ng else '', 'se': '', 'seeds': len(ng.get(q, []))})
    titles = ['Memory agent: optimal after last push (rate)', 'Memory agent: human effort (cells pushed)',
              'Groups formed in the replay buffer']
    for ax, title in zip(axes, titles):
        ax.set_xscale('log')
        ax.set_xlabel('Training episodes in the replay buffer', color=TEXT2)
        ax.set_title(title, fontsize=10, color=TEXT, loc='left')
        style(ax)
    axes[0].set_ylim(-0.05, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(tasks), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / 'buffer_size.png', dpi=160)
    plt.close(fig)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results-dir', type=Path, default=RESULTS)
    ap.add_argument('--q-episodes', type=int, default=None, help='training size for comparison.png (default: largest)')
    args = ap.parse_args(argv)
    rows, groups = load(args.results_dir)
    out = args.results_dir / 'figures'
    out.mkdir(exist_ok=True)
    q = args.q_episodes or max(r['q_episodes'] for r in rows)
    single = [r for r in rows if r['task'] in TASK_ORDER]
    summary = comparison(single, out, q) + buffer_size(single, groups, out) + which(rows, out, q)
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['figure', 'task', 'agent', 'metric', 'mean', 'se', 'seeds'])
        w.writeheader()
        w.writerows(summary)
    print(f'wrote {out}/comparison.png, buffer_size.png, which.png, summary.csv')


if __name__ == '__main__':
    main()
