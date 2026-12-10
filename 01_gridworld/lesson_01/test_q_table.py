
from gridworld import GridWorld
from agent import QLearningAgent

# Create environment
env = GridWorld()

# Create Q-learning agent
agent = QLearningAgent(env.states, env.actions)

# Display Q-values for the starting state
print("Starting state:", env.start_position)

print("\nInitial Q-values:")

for action, value in agent.q_table[env.start_position].items():
    print(f"{action}: {value}")

# Check the size of the Q-table
print("\nNumber of states:", len(agent.q_table))

total_entries = sum(
    len(actions)
    for actions in agent.q_table.values()
)

print("Total Q-values:", total_entries)
