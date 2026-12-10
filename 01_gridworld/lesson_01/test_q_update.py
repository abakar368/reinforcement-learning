
from gridworld import GridWorld
from agent import QLearningAgent

env = GridWorld()

agent = QLearningAgent(
    env.states,
    env.actions,
    epsilon=0.1,
    alpha=0.1,
    gamma=env.gamma
)

# Test 1: Normal movement with a future Q-value
state = (4, 0)
action = "up"
next_state = (3, 0)
reward = -1
done = False

# Set one future Q-value to 2.0
agent.q_table[next_state]["right"] = 2.0

new_q = agent.update(
    state, action, reward, next_state, done
)

print("Test 1: Normal Q-value update")
print("Updated Q-value:", new_q)

# Test 2: Reaching the goal
state = (0, 3)
action = "right"
next_state = (0, 4)
reward = 10
done = True

new_q = agent.update(
    state, action, reward, next_state, done
)

print("\nTest 2: Terminal Q-value update")
print("Updated Q-value:", new_q)
