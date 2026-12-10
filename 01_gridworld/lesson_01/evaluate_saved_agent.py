
from pathlib import Path

from gridworld import GridWorld
from agent import QLearningAgent


# Create environment
env = GridWorld()

# Create a fresh agent
agent = QLearningAgent(
    states=env.states,
    actions=env.actions,
    epsilon=0.0,
    alpha=0.1,
    gamma=env.gamma
)

# Load the previously trained Q-table
model_path = Path("models/gridworld_q_table.json")

agent.load_q_table(model_path)

print("Trained Q-table loaded successfully!")


# Evaluation configuration
evaluation_episodes = 100

evaluation_rewards = []
evaluation_steps = []
successes = 0


# Evaluation loop
for episode in range(evaluation_episodes):

    state = env.reset()
    total_reward = 0
    steps = 0
    done = False

    while not done:

        # Select action using learned Q-values
        action = agent.select_action(state)

        # Environment responds
        next_state, reward, done = env.step(action)

        state = next_state
        total_reward += reward
        steps += 1

        # No Q-table update during evaluation

    evaluation_rewards.append(total_reward)
    evaluation_steps.append(steps)

    if state == env.goal_position:
        successes += 1


# Calculate evaluation metrics
average_reward = sum(evaluation_rewards) / evaluation_episodes

average_steps = sum(evaluation_steps) / evaluation_episodes

success_rate = (
    successes / evaluation_episodes
) * 100


# Display results
print("\n========== SAVED AGENT EVALUATION ==========")

print("Evaluation episodes:", evaluation_episodes)

print("Goals reached:", successes)

print(f"Success rate: {success_rate:.2f}%")

print(f"Average reward: {average_reward:.2f}")

print(f"Average steps: {average_steps:.2f}")
