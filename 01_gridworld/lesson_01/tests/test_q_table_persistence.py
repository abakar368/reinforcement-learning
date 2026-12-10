
from gridworld import GridWorld
from agent import QLearningAgent


def test_q_table_save_and_load(tmp_path):

    env = GridWorld()

    # Create original agent
    agent = QLearningAgent(
        env.states,
        env.actions
    )

    # Give the Q-table some values
    agent.q_table[env.start_position]["up"] = 3.5
    agent.q_table[env.start_position]["right"] = 1.2

    # Save the Q-table
    filepath = tmp_path / "q_table.json"
    agent.save_q_table(filepath)

    # Create a fresh agent
    new_agent = QLearningAgent(
        env.states,
        env.actions
    )

    # Load the saved Q-table
    new_agent.load_q_table(filepath)

    # Verify that the original and loaded tables match
    assert new_agent.q_table == agent.q_table

    assert new_agent.q_table[env.start_position]["up"] == 3.5
    assert new_agent.q_table[env.start_position]["right"] == 1.2
