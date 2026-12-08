import random

import numpy as np
import pytest

from agents import MemoryAgent, QLearningAgent
from arm_experiment import baseline_from, group_report, run_episode, train
from arm_human import ArmHuman
from armgrid import TASKS, ArmAction, ArmGrid, ArmOracle
from bajcsy import BajcsyAgent, deformation_weights


def expected_cost(env):
    # what an agent optimising expected return over `care` pays for entering a state
    return lambda s: 1 + env.p_care * env.spec.weight * env.feature(s)


@pytest.mark.parametrize('task', list(TASKS))
def test_regimes_disagree_and_expected_return_follows_the_common_one(task):
    env = ArmGrid(task)
    env.reset(care=False)
    short = env.plan(env.start, env.step_cost)
    env.reset(care=True)
    careful = env.plan(env.start, env.step_cost)
    assert len(careful) > len(short)  # caring costs a detour
    assert sum(env.feature(s) for s in careful[1:]) < sum(env.feature(s) for s in short[1:])
    avg = env.plan(env.start, expected_cost(env))
    assert len(avg) == len(short)  # the expected-return route is the short one: wrong when the human cares
    assert env.feature(env.start) > 0 or task == 'laptop'  # table and cup start wrong, as in the paper


def test_obstacles_block_moves():
    env = ArmGrid('table')
    assert env.blocked((5, 3, 1, 0)) and not env.blocked((5, 3, 2, 0))
    assert env.move((3, 3, 0, 0), ArmAction.FORWARD) is None
    cup = ArmGrid('cup')
    assert cup.move((3, 3, 0, 0), ArmAction.FORWARD) is None  # upright under the shelf
    assert cup.move((3, 3, 0, 1), ArmAction.FORWARD) == (4, 3, 0, 1)  # tilted fits
    laptop = ArmGrid('laptop')
    assert ArmAction.TILT not in laptop.actions and laptop.move((5, 3, 0, 0), ArmAction.FORWARD) == (6, 3, 0, 0)


def test_laptop_feature_is_graded_distance():
    env = ArmGrid('laptop')
    assert env.feature((5, 3, 0, 0)) == 1.0
    assert env.feature((5, 4, 2, 0)) == pytest.approx(2 / 3)
    assert env.feature((5, 6, 0, 0)) == 0.0 and env.feature((0, 3, 0, 0)) == 0.0


def test_shove_is_ordinary_steps_and_rejects_blocked():
    env = ArmGrid('laptop')
    env.reset(care=True)
    pos, total, _ = env.shove(ArmAction.LEFT, 2)
    assert pos == (0, 5, 0, 0) and env.steps == 2 and total == env.accrued == -2.0
    with pytest.raises(ValueError):
        ArmGrid('table').shove(ArmAction.UP, 1)  # already at the top


def test_human_only_intervenes_when_care_and_wrong():
    env = ArmGrid('table')
    human = ArmHuman(env, random.Random(0))
    env.reset(care=False)
    human.reset()
    assert human.intervene(ArmAction.FORWARD) is None
    env.reset(care=True)
    human.reset()
    human.delay = 0
    assert human.intervene(ArmOracle(env).optimal_actions()[0]) is None  # doing the right thing
    push = None
    for _ in range(3):  # within the reaction delay
        push = push or human.intervene(ArmAction.FORWARD)
    assert push == (ArmAction.DOWN, 1)


def test_deformation_weights_fade_from_one_to_zero():
    w = deformation_weights(10)
    assert w[0] == 1.0 and w[-1] == 0.0 and np.all(np.diff(w) <= 1e-12)


def test_bajcsy_update_raises_task_weight_and_replans():
    env = ArmGrid('table')
    env.reset(care=True)
    agent = BajcsyAgent(env, alpha=0.3)
    before = agent.plan(env.start)
    agent.observe_correction(env.start, ArmAction.DOWN, 1, env.move(env.start, ArmAction.DOWN))
    assert agent.theta[1] > 0 and agent.updates == 1
    after = agent.plan(env.start)
    assert sum(env.feature(s) for s in after) < sum(env.feature(s) for s in before)
    agent.reset()
    assert agent.theta.tolist() == [1.0, 0.0]


@pytest.fixture(scope='module')
def trained():
    return {task: train(task, 6000, seed=0, cache=False) for task in TASKS}


@pytest.mark.parametrize('task', list(TASKS))
def test_buffer_groups_split_by_care(trained, task):
    env, memory = trained[task]
    report = group_report(memory)
    assert len(report) == 2
    assert all(g['informative_purity'] == 1.0 for g in report)
    # without a correction the memory agent is the baseline
    q = baseline_from(memory, env)
    for care in (False, True):
        a = run_episode(env, memory, care, None)
        b = run_episode(env, q, care, None)
        assert a['path'] == b['path']


@pytest.mark.parametrize('task', list(TASKS))
def test_memory_agent_adapts_after_correction_and_baseline_does_not(trained, task):
    env, memory = trained[task]
    q = baseline_from(memory, env)
    mem_rows = [run_episode(env, memory, True, ArmHuman(env, random.Random(i))) for i in range(5)]
    q_rows = [run_episode(env, q, True, ArmHuman(env, random.Random(i))) for i in range(5)]
    assert all(r['adapted'] for r in mem_rows)
    assert sum(r['effort_cells'] for r in mem_rows) <= sum(r['effort_cells'] for r in q_rows)
    assert np.mean([r['regret'] for r in mem_rows]) < np.mean([r['regret'] for r in q_rows])
    # no human, no care: everyone is optimal
    assert run_episode(env, memory, False, ArmHuman(env, random.Random(0)))['regret'] == 0


def test_multiple_shoves_accumulate_evidence():
    env, memory = train('laptop', 6000, seed=0, cache=False)
    env.reset(care=True)
    memory.reset()
    s = (2, 3, 0, 0)
    memory.observe_correction(s, ArmAction.LEFT, 1, (2, 4, 0, 0))
    first = memory.chosen
    assert first is not None and memory.last_choice == 'filter'
    memory.observe_correction((0, 3, 0, 0), ArmAction.BACK, 1, (0, 3, 0, 0))  # empty push: no new evidence
    assert memory.chosen == first
