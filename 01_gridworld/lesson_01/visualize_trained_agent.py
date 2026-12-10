
import matplotlib.pyplot as plt
from pathlib import Path

from gridworld import GridWorld
from agent import QLearningAgent


# Create environment
env = GridWorld()

# Create agent
agent = QLearningAgent(
    states=env.states,
    actions=env.actions,
    epsilon=0.0,
    alpha=0.1,
    gamma=env.gamma
)

# Load previously trained Q-table
model_path = Path("models/gridworld_q_table.json")
agent.load_q_table(model_path)

print("Trained agent loaded successfully!")

# Reset environment
state = env.reset()

total_reward = 0
steps = 0
done = False

# Create one animation window
plt.ion()

fig, ax = plt.subplots(figsize=(6, 6))

# Show starting position before movement
env.render(ax)
plt.pause(1.5)

print("\nAgent navigation started!\n")

# Let the trained agent navigate
while not done:

    # Choose action using learned Q-values
    action = agent.select_action(state)

    # Execute action
    next_state, reward, done = env.step(action)

    # Update tracking information
    state = next_state
    total_reward += reward
    steps += 1

    print(
        f"Step: {steps}, "
        f"Action: {action}, "
        f"Position: {state}, "
        f"Reward: {reward}"
    )

    # Update the animation
    env.render(ax)
    plt.pause(0.8)


# Display final results
print("\nNavigation completed!")
print("Total steps:", steps)
print("Total reward:", total_reward)

if state == env.goal_position:
    print("Result: Goal reached!")
else:
    print("Result: Goal not reached!")

plt.ioff()
plt.show()
