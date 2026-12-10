from gridworld import GridWorld
from agent import RandomAgent


# Create environment and agent
env = GridWorld()
agent = RandomAgent(env.actions)

# Start a new episode
state = env.reset()

total_reward = 0
steps = 0
done = False

# Agent-environment interaction
while not done:

    # Agent chooses an action
    action = agent.select_action(state)

    # Environment responds
    next_state, reward, done = env.step(action)

    # Track performance
    total_reward += reward
    steps += 1

    print(
        f"Step: {steps}, "
        f"State: {state}, "
        f"Action: {action}, "
        f"Next state: {next_state}, "
        f"Reward: {reward}"
    )

    # Move to the next state
    state = next_state


# Display episode results
print("\nEpisode finished!")
print("Total steps:", steps)
print("Total reward:", total_reward)

if state == env.goal_position:
    print("Result: Goal reached!")
else:
    print("Result: Maximum steps reached!")