
from gridworld import GridWorld
from agent import QLearningAgent

import matplotlib.pyplot as plt

from pathlib import Path


# Create environment
env = GridWorld()

# Training configuration
episodes = 2000

# Create Q-learning agent
agent = QLearningAgent(
    states=env.states,
    actions=env.actions,
    epsilon=1.0,
    alpha=0.1,
    gamma=env.gamma
)

# Exploration decay settings
epsilon_decay = 0.995
min_epsilon = 0.01

# Store training results
episode_rewards = []
episode_successes = []


# Training loop
for episode in range(1, episodes + 1):

    state = env.reset()
    total_reward = 0
    done = False

    while not done:

        # Agent chooses an action
        action = agent.select_action(state)

        # Environment responds
        next_state, reward, done = env.step(action)

        # Agent learns from the experience
        agent.update(
            state,
            action,
            reward,
            next_state,
            done
        )

        # Move to the next state
        state = next_state

        total_reward += reward

    # Record episode performance
    episode_rewards.append(total_reward)

    reached_goal = state == env.goal_position
    episode_successes.append(reached_goal)

    # Reduce exploration gradually
    agent.epsilon = max(
        min_epsilon,
        agent.epsilon * epsilon_decay
    )

    # Display progress every 100 episodes
    if episode % 100 == 0:

        average_reward = sum(
            episode_rewards[-100:]
        ) / 100

        successful_episodes = sum(
            episode_successes[-100:]
        )

        print(
            f"Episode: {episode:4d} | "
            f"Average reward: {average_reward:7.2f} | "
            f"Goals reached: {successful_episodes}/100 | "
            f"Epsilon: {agent.epsilon:.3f}"
        )


print("\nTraining completed!")

# Save the trained Q-table
model_path = Path("models/gridworld_q_table.json")

model_path.parent.mkdir(parents=True, exist_ok=True)

agent.save_q_table(model_path)

print(f"Q-table saved to: {model_path}")



# =====================================
# EVALUATION
# =====================================

evaluation_episodes = 100

# Disable epsilon exploration
agent.epsilon = 0.0

evaluation_rewards = []
evaluation_steps = []
successes = 0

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

        # No Q-value update during evaluation

    evaluation_rewards.append(total_reward)
    evaluation_steps.append(steps)

    if state == env.goal_position:
        successes += 1


# Calculate evaluation metrics
average_reward = sum(evaluation_rewards) / evaluation_episodes
average_steps = sum(evaluation_steps) / evaluation_episodes
success_rate = (successes / evaluation_episodes) * 100


print("\n========== EVALUATION RESULTS ==========")
print("Evaluation episodes:", evaluation_episodes)
print("Goals reached:", successes)
print(f"Success rate: {success_rate:.2f}%")
print(f"Average reward: {average_reward:.2f}")
print(f"Average steps: {average_steps:.2f}")

# =====================================
# LEARNING CURVES
# =====================================

window = 100

moving_avg_rewards = []
moving_success_rates = []

for i in range(len(episode_rewards)):

    start = max(0, i - window + 1)

    recent_rewards = episode_rewards[start:i + 1]
    recent_successes = episode_successes[start:i + 1]

    avg_reward = sum(recent_rewards) / len(recent_rewards)

    success_rate = (
        sum(recent_successes) / len(recent_successes)
    ) * 100

    moving_avg_rewards.append(avg_reward)
    moving_success_rates.append(success_rate)


plt.figure(figsize=(10, 5))

plt.plot(
    range(1, episodes + 1),
    moving_avg_rewards
)

plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning: Average Reward During Training")

plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, episodes + 1),
    moving_success_rates
)

plt.xlabel("Episode")
plt.ylabel("Success Rate (%)")
plt.title("Q-Learning: Success Rate During Training")

plt.ylim(0, 105)
plt.grid(True)
plt.tight_layout()

plt.show()