
import pytest

from gridworld import GridWorld
from agent import QLearningAgent


def test_q_table_initialization():

    env = GridWorld()

    agent = QLearningAgent(
        env.states,
        env.actions
    )

    assert len(agent.q_table) == 22

    for state in env.states:

        assert len(agent.q_table[state]) == 4

        for value in agent.q_table[state].values():
            assert value == 0.0


def test_exploration_selects_valid_action():

    env = GridWorld()

    agent = QLearningAgent(
        env.states,
        env.actions,
        epsilon=1.0
    )

    state = env.start_position

    for _ in range(20):

        action = agent.select_action(state)

        assert action in env.actions


def test_exploitation_selects_best_action():

    env = GridWorld()

    agent = QLearningAgent(
        env.states,
        env.actions,
        epsilon=0.0
    )

    state = env.start_position

    agent.q_table[state] = {
        "up": 2.0,
        "down": -1.0,
        "left": 0.5,
        "right": 1.0
    }

    action = agent.select_action(state)

    assert action == "up"


def test_nonterminal_q_update():

    env = GridWorld()

    agent = QLearningAgent(
        env.states,
        env.actions,
        alpha=0.1,
        gamma=0.9
    )

    state = (4, 0)
    next_state = (3, 0)
    action = "up"

    agent.q_table[next_state]["right"] = 2.0

    new_q = agent.update(
        state,
        action,
        -1,
        next_state,
        False
    )

    assert new_q == pytest.approx(0.08)


def test_terminal_q_update():

    env = GridWorld()

    agent = QLearningAgent(
        env.states,
        env.actions,
        alpha=0.1,
        gamma=0.9
    )

    state = (0, 3)
    next_state = (0, 4)
    action = "right"

    new_q = agent.update(
        state,
        action,
        10,
        next_state,
        True
    )

    assert new_q == pytest.approx(1.0)
