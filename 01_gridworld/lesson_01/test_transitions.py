
from gridworld import GridWorld

env = GridWorld()

# Test 1: Normal movement
state = (4, 0)
action = "up"

next_state = env.get_next_state(state, action)
reward = env.get_reward(state, action, next_state)

print("Test 1: Normal movement")
print("Next state:", next_state)
print("Reward:", reward)

# Test 2: Obstacle collision
state = (2, 0)
action = "right"

next_state = env.get_next_state(state, action)
reward = env.get_reward(state, action, next_state)

print("\nTest 2: Obstacle collision")
print("Next state:", next_state)
print("Reward:", reward)

# Test 3: Boundary collision
state = (0, 0)
action = "up"

next_state = env.get_next_state(state, action)
reward = env.get_reward(state, action, next_state)

print("\nTest 3: Boundary collision")
print("Next state:", next_state)
print("Reward:", reward)

# Test 4: Goal reached
state = (0, 3)
action = "right"

next_state = env.get_next_state(state, action)
reward = env.get_reward(state, action, next_state)

print("\nTest 4: Goal reached")
print("Next state:", next_state)
print("Reward:", reward)
