
from gridworld import GridWorld

env = GridWorld()

# Test 1: Reset
state = env.reset()
print("Initial state:", state)

# Test 2: Normal movement
state, reward, done = env.step("right")
print("After moving right:", state)
print("Reward:", reward)
print("Episode ended:", done)

# Test 3: Attempt to hit an obstacle
env.reset()
env.agent_position = (1, 0)

state, reward, done = env.step("right")
print("\nObstacle test:")
print("Position:", state)
print("Reward:", reward)
print("Episode ended:", done)

# Test 4: Attempt to leave the grid
env.reset()

state, reward, done = env.step("left")
print("\nBoundary test:")
print("Position:", state)
print("Reward:", reward)
print("Episode ended:", done)
