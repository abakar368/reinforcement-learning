
from gridworld import GridWorld
from agent import PolicyAgent

env = GridWorld()
agent = PolicyAgent(env.goal_position)

state = env.reset()

total_reward = 0
steps = 0
done = False

while not done:

    action = agent.select_action(state)

    next_state, reward, done = env.step(action)

    total_reward += reward
    steps += 1

    print(
        f"Step: {steps}, "
        f"State: {state}, "
        f"Action: {action}, "
        f"Next state: {next_state}, "
        f"Reward: {reward}"
    )

    state = next_state

print("\nEpisode finished!")
print("Total steps:", steps)
print("Total reward:", total_reward)

if state == env.goal_position:
    print("Result: Goal reached!")
else:
    print("Result: Maximum steps reached!")
