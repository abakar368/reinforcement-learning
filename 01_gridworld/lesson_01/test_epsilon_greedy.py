
from gridworld import GridWorld
from agent import QLearningAgent

env = GridWorld()

agent = QLearningAgent(
    env.states,
    env.actions,
    epsilon=0.1
)

state = env.start_position

print("Current state:", state)
print("Epsilon:", agent.epsilon)

print("\nInitial Q-values:")
print(agent.q_table[state])

print("\nSelected actions:")

for i in range(10):
    action = agent.select_action(state)
    print(f"Selection {i + 1}: {action}")
