
from gridworld import GridWorld

env = GridWorld()

print("Number of states:", len(env.states))
print("States:", sorted(env.states))

print("\nAvailable actions:", env.actions)
print("Discount factor:", env.gamma)
