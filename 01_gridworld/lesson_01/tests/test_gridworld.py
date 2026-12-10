
import pytest

from gridworld import GridWorld


def test_reset():
    env = GridWorld()

    env.agent_position = (2, 2)
    env.step_count = 10

    state = env.reset()

    assert state == env.start_position
    assert env.step_count == 0


def test_state_space():
    env = GridWorld()

    assert len(env.states) == 22
    assert env.goal_position in env.states
    assert env.obstacles.isdisjoint(env.states)


def test_normal_transition():
    env = GridWorld()

    next_state = env.get_next_state((4, 0), "up")

    assert next_state == (3, 0)


def test_obstacle_collision():
    env = GridWorld()

    next_state = env.get_next_state((2, 0), "right")

    assert next_state == (2, 0)


def test_boundary_collision():
    env = GridWorld()

    next_state = env.get_next_state((0, 0), "up")

    assert next_state == (0, 0)


def test_obstacle_reward():
    env = GridWorld()

    state = (2, 0)
    action = "right"
    next_state = env.get_next_state(state, action)

    reward = env.get_reward(state, action, next_state)

    assert reward == -5


def test_boundary_reward():
    env = GridWorld()

    state = (0, 0)
    action = "up"
    next_state = env.get_next_state(state, action)

    reward = env.get_reward(state, action, next_state)

    assert reward == -2


def test_goal_reward():
    env = GridWorld()

    state = (0, 3)
    action = "right"
    next_state = env.get_next_state(state, action)

    reward = env.get_reward(state, action, next_state)

    assert reward == 10


def test_step_updates_position():
    env = GridWorld()

    state, reward, done = env.step("up")

    assert state == (3, 0)
    assert env.agent_position == (3, 0)
    assert reward == -1
    assert done is False


def test_goal_terminates_episode():
    env = GridWorld()

    env.agent_position = (0, 3)

    state, reward, done = env.step("right")

    assert state == env.goal_position
    assert reward == 10
    assert done is True


def test_max_steps_terminates_episode():
    env = GridWorld()

    env.max_steps = 1

    state, reward, done = env.step("up")

    assert done is True


def test_invalid_action():
    env = GridWorld()

    with pytest.raises(ValueError):
        env.get_next_state((4, 0), "jump")
